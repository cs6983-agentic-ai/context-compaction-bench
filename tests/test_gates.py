"""Gates G1/G2/G3 (spec §10, §11; PREREG.draft §9): table-driven tests of every branch."""
import csv
import json

import pytest

from harness import gates
from harness.gates import (FAIL, MISSING, PASS, WARN, G1Params, G2Params, G3Params, PilotResult,
                           gate_g1, gate_g2, gate_g3)


def smoke(parse=0.0, error=0.0, su=20.0, n=20, empty=0, model="hosted_vllm/m"):
    agent_error = round(error * n)
    return {"n_episodes": n, "agent_calls": 400, "parse_failure_rate": parse,
            "agent_error_rate": agent_error / n,
            "terminations": {"user_stop": n - agent_error - empty, "agent_error": agent_error,
                             **({"agent_empty": empty} if empty else {})},
            "episodes_per_gpu_hour": 100.0, "charge_factor": 0.5,
            "projected_sweep_su": su, "config": {"model": model}}


OK = smoke()
# balance 84: 0.8 x 84 = 67.2 SU; a sweep fits when projected x 1.25 <= 67.2 (<= 53.76)
G1_CASES = [
    # id, smokes, balance, outcome, chosen-model text in decision
    ("both pass -> qwen3.5-9b", {"qwen3.5-9b": OK, "qwen3-8b": OK}, 84, PASS, "qwen3.5-9b (spec §10 step 1"),
    ("9b parse fails -> 8b", {"qwen3.5-9b": smoke(parse=0.021), "qwen3-8b": OK}, 84, PASS, "qwen3-8b (spec §10 step 2"),
    ("9b parse at the limit passes", {"qwen3.5-9b": smoke(parse=0.02), "qwen3-8b": OK}, 84, PASS, "qwen3.5-9b"),
    ("9b errors fail -> 8b", {"qwen3.5-9b": smoke(error=0.05), "qwen3-8b": OK}, 84, PASS, "qwen3-8b"),
    ("9b empty endings count as errors", {"qwen3.5-9b": smoke(empty=1), "qwen3-8b": OK}, 84, PASS, "qwen3-8b"),
    ("9b over budget -> 8b", {"qwen3.5-9b": smoke(su=60), "qwen3-8b": smoke(su=26)}, 84, PASS, "qwen3-8b"),
    ("budget at the limit passes", {"qwen3.5-9b": smoke(su=53.76)}, 84, PASS, "qwen3.5-9b"),
    ("9b missing parse rate -> 8b", {"qwen3.5-9b": smoke(parse=None), "qwen3-8b": OK}, 84, PASS, "qwen3-8b"),
    ("only 8b smoked", {"qwen3-8b": OK}, 84, PASS, "qwen3-8b (spec §10 step 2"),
    ("both fail -> smoke 14b", {"qwen3.5-9b": smoke(su=99), "qwen3-8b": smoke(su=99)}, 84, FAIL, "smoke-test qwen3-14b"),
    ("all three fail -> step 4", {"qwen3.5-9b": smoke(su=99), "qwen3-8b": smoke(su=99),
                                  "qwen3-14b": smoke(su=99)}, 84, FAIL, "step 4"),
]


@pytest.mark.parametrize("smokes,balance,outcome,text", [c[1:] for c in G1_CASES],
                         ids=[c[0] for c in G1_CASES])
def test_g1_tree(smokes, balance, outcome, text):
    d = gate_g1(smokes, balance)
    assert d.outcome == outcome
    assert text in d.decision


@pytest.mark.parametrize("su,balance,sim", [
    (20, 84, "qwen3-8b also serves as the user simulator"),   # 3 x 20 x 1.25 = 75 > 67.2
    (17, 84, "Qwen3-32B-FP8 user simulator"),                 # 3 x 17 x 1.25 = 63.75 <= 67.2
])
def test_g1_simulator_branch(su, balance, sim):
    d = gate_g1({"qwen3-8b": smoke(su=su)}, balance)
    assert d.outcome == PASS
    assert sim in d.decision
    assert d.checks[-1].draft                # the 3x simulator cost is our assumption


def test_g1_error_rate_falls_back_to_the_summary_field():
    s = smoke()
    del s["terminations"]
    s["agent_error_rate"] = 0.04
    assert gates.agent_error_rate(s) == 0.04
    assert gate_g1({"qwen3-8b": s}, 84).outcome == FAIL


def test_g1_thresholds_are_parameters():
    s = {"qwen3.5-9b": smoke(parse=0.03)}
    assert gate_g1(s, 84).outcome == FAIL
    assert gate_g1(s, 84, G1Params(max_parse_failure_rate=0.05)).outcome == PASS


# --------------------------------------------------------------------------- #
# G2
# --------------------------------------------------------------------------- #
def pilot(**kw):
    base = dict(model="qwen3-8b", n_done=20, accuracy=0.55, firing_rate=0.95,
                request_share=0.9, pilot_su=0.4, terminations={"user_stop": 20}, crashes=0,
                balance=80.0)
    return PilotResult(**{**base, **kw})


# Tests use balance 120: pilot_su 0.4 / 20 x 3354 = 67.08 SU; x 1.25 = 83.85 <= 0.8 x 120 = 96
G2_CASES = [
    # id, overrides, outcome, failing check (prefix) or None, action text
    ("all pass", {}, PASS, None, "Commit analysis/study/PREREG.md"),
    ("episodes missing", {"n_done": 19}, FAIL, "episodes complete", "Resubmit the pilot"),
    ("accuracy below floor", {"accuracy": 0.39}, FAIL, "L0 accuracy", "Next branch of spec §10"),
    ("accuracy at floor", {"accuracy": 0.40}, PASS, None, ""),
    ("accuracy missing", {"accuracy": None}, FAIL, "L0 accuracy", "Next branch"),
    ("firing below 70%", {"firing_rate": 0.65}, FAIL, "firing rate", "Lower the 0.25 factor"),
    ("request below 0.80", {"request_share": 0.75}, FAIL, "request before", "raise the factor to 0.35"),
    ("request missing (nothing fired)", {"request_share": None}, FAIL, "request before", "raise"),
    ("a crash", {"crashes": 1}, FAIL, "crashes", "blocked until diagnosed"),
    ("an overflow", {"terminations": {"user_stop": 19, "context_window_exceeded": 1}}, FAIL,
     "context overflows", "blocked until diagnosed"),
    ("over budget", {"pilot_su": 0.9}, FAIL, "projected sweep SU", "cut order"),
    ("no SU figure", {"pilot_su": None}, FAIL, "projected sweep SU", "cut order"),
    ("timeouts warn only", {"terminations": {"user_stop": 18, "timeout": 2}}, PASS, None,
     "Advisory: timeout rate"),
]


@pytest.mark.parametrize("over,outcome,failing,action", [c[1:] for c in G2_CASES],
                         ids=[c[0] for c in G2_CASES])
def test_g2(over, outcome, failing, action):
    d = gate_g2(pilot(**{"balance": 120.0, **over}))
    assert d.outcome == outcome
    bad = [c.name for c in d.checks if c.result in (FAIL, MISSING)]
    if failing is None:
        assert bad == []
    else:
        assert len(bad) == 1 and bad[0].startswith(failing)
    assert any(action in a for a in d.actions)


def test_g2_projection_and_warn():
    d = gate_g2(pilot(balance=120.0, terminations={"user_stop": 18, "timeout": 2}))
    assert d.inputs["projected_sweep_su"] == pytest.approx(0.4 / 20 * 3354)
    timeout = next(c for c in d.checks if c.name.startswith("timeout"))
    assert timeout.result == WARN and timeout.value == 0.1 and timeout.draft


def test_g2_draft_marks_follow_the_prereg_u_items():
    d = gate_g2(pilot(balance=120.0))
    drafts = {c.name.split(" (")[0] for c in d.checks if c.draft}
    assert drafts == {"request before first fire", "crashes", "context overflows",
                      "timeout rate"}
    assert "[U11]" in next(c.source for c in d.checks if c.name.startswith("request"))


def test_g2_thresholds_are_parameters():
    assert gate_g2(pilot(balance=120.0, firing_rate=0.6)).outcome == FAIL
    assert gate_g2(pilot(balance=120.0, firing_rate=0.6),
                   G2Params(min_firing_rate=0.5)).outcome == PASS


# --------------------------------------------------------------------------- #
# G3
# --------------------------------------------------------------------------- #
# seed 1: 25 SU over 1677 episodes -> seed 2 full 25 SU, core 25 x 3/13 = 5.77 SU
G3_CASES = [
    ("full seed 2 fits", 40.0, PASS, "all 13 conditions", 1),
    ("at the limit", 37.5, PASS, "all 13 conditions", 1),
    ("core cells only", 20.0, FAIL, "core cells", 1),
    ("not even core cells", 8.0, FAIL, "core cells", 2),
]


@pytest.mark.parametrize("remaining,outcome,text,n_actions", [c[1:] for c in G3_CASES],
                         ids=[c[0] for c in G3_CASES])
def test_g3(remaining, outcome, text, n_actions):
    d = gate_g3(remaining, 25.0, 1677)
    assert d.outcome == outcome and text in d.decision
    assert len(d.actions) == n_actions


def test_g3_scales_a_partial_seed1_to_a_full_seed():
    d = gate_g3(40.0, 12.5, 838)
    assert d.inputs["seed2_full_su"] == pytest.approx(12.5 / 838 * 1677)
    assert d.inputs["seed2_core_su"] == pytest.approx(12.5 / 838 * 1677 * 3 / 13)


def test_g3_without_seed1_cost():
    d = gate_g3(40.0, 0.0, 0)
    assert d.outcome == FAIL and d.checks[0].result == MISSING


def test_g3_factor_is_a_parameter():
    assert gate_g3(30.0, 25.0, 1677).outcome == FAIL
    assert gate_g3(30.0, 25.0, 1677, G3Params(factor=1.2)).outcome == PASS


# --------------------------------------------------------------------------- #
# Markdown record and CLI
# --------------------------------------------------------------------------- #
def test_markdown_record():
    d = gate_g2(pilot(balance=120.0))
    d.overrides = {"min_request_share": 0.75}
    md = gates.to_markdown(d, date="2026-11-25")
    assert md.startswith("### Gate G2 (2026-11-25): PASS")
    assert "| request before first fire (request_any) † | 90.0% | ≥ 80.0% | PASS |" in md
    assert "† Threshold not yet approved" in md
    assert "`min_request_share` = 0.75" in md
    assert '"projected_sweep_su"' in md


def _write_smoke(tmp_path, name, **kw):
    p = tmp_path / name / "smoke_summary.json"
    p.parent.mkdir()
    p.write_text(json.dumps(smoke(model=f"hosted_vllm/{name}", **kw)))
    return str(p)


def test_cli_g1(tmp_path, capsys):
    a = _write_smoke(tmp_path, "qwen3-8b")
    b = _write_smoke(tmp_path, "qwen3.5-9b", parse=0.1)
    stem = tmp_path / "rec" / "g1"
    assert gates.main(["g1", a, b, "--balance", "84", "--out", str(stem)]) == 0
    assert "agent model qwen3-8b" in capsys.readouterr().out
    rec = json.loads((tmp_path / "rec" / "g1.json").read_text())
    assert rec["gate"] == "G1" and rec["inputs"]["candidates"] == ["qwen3.5-9b", "qwen3-8b"]
    assert (tmp_path / "rec" / "g1.md").read_text().startswith("### Gate G1")
    assert gates.main(["g1", a, b, "--balance", "84", "--param",
                       "max_parse_failure_rate=0.2"]) == 0
    assert "agent model qwen3.5-9b" in capsys.readouterr().out
    assert gates.main(["g1", a, "--balance", "10"]) == 1


def test_cli_rejects_unknown_param(tmp_path):
    a = _write_smoke(tmp_path, "qwen3-8b")
    with pytest.raises(SystemExit, match="min_bogus"):
        gates.main(["g1", a, "--balance", "84", "--param", "min_bogus=1"])


def _pilot_run(tmp_path, accuracies, terms=None, su=0.4, statuses=("done",) * 20):
    run = tmp_path / "pilot-qwen3-8b"
    (run / "eval").mkdir(parents=True)
    (run / "replay").mkdir()
    with open(run / "eval" / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode_id", "policy", "termination", "accuracy"])
        w.writeheader()
        for i, acc in enumerate(accuracies):
            w.writerow({"episode_id": f"e{i}", "policy": "L0",
                        "termination": (terms or {}).get(i, "user_stop"), "accuracy": acc})
    pooled = {"episodes": 20, "fired": 19, "firing_rate": 0.95,
              "request_any_before_first_fire": 0.8947}
    (run / "replay" / "l0.json").write_text(json.dumps(
        {"results": {"traces": {"0.3": {"pooled": pooled}, "0.5": {"pooled": pooled}}}}))
    (run / "run.json").write_text(json.dumps(
        {"su_used_total": su, "runs": [{"manifest": {"name": "pilot-qwen3-8b"}}]}))
    with open(run / "attempts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode_id", "status"])
        w.writeheader()
        w.writerows({"episode_id": f"e{i}", "status": s} for i, s in enumerate(statuses))
    return run


def test_load_pilot(tmp_path):
    run = _pilot_run(tmp_path, [1.0] * 10 + [0.0] * 9 + [0.5],
                     terms={3: "timeout", 4: "context_window_exceeded"},
                     statuses=("done",) * 20 + ("exception",))
    r = gates.load_pilot(run, 120.0)
    assert r.model == "qwen3-8b" and r.n_done == 20
    assert r.accuracy == pytest.approx(10.5 / 20)
    assert (r.firing_rate, r.request_share, r.pilot_su) == (0.95, 0.8947, 0.4)
    assert r.terminations == {"user_stop": 18, "timeout": 1, "context_window_exceeded": 1}
    assert r.crashes == 1
    assert gates.load_pilot(run, 120.0, pilot_su=0.2).pilot_su == 0.2


def test_cli_g2(tmp_path, capsys):
    run = _pilot_run(tmp_path, [1.0] * 12 + [0.0] * 8)
    assert gates.main(["g2", "--run", str(run), "--balance", "120",
                       "--out", str(run / "gates" / "g2")]) == 0
    assert "qwen3-8b: pilot passes G2" in capsys.readouterr().out
    assert (run / "gates" / "g2.md").exists()
    assert gates.main(["g2", "--run", str(run), "--balance", "50"]) == 1


def test_cli_g3(tmp_path, capsys):
    run = tmp_path / "core"
    run.mkdir()
    (run / "run.json").write_text(json.dumps(
        {"su_by_label": {"seed1": 25.0}, "progress": {"1": {"done": 1677, "total": 1677}}}))
    assert gates.main(["g3", "--run", str(run), "--balance", "40"]) == 0
    assert gates.main(["g3", "--run", str(run), "--balance", "20"]) == 1
    assert "core cells" in capsys.readouterr().out
    (run / "run.json").write_text(json.dumps({"su_by_label": {}}))
    with pytest.raises(SystemExit, match="make collect"):
        gates.main(["g3", "--run", str(run), "--balance", "40"])
    assert gates.main(["g3", "--run", str(run), "--balance", "40", "--seed1-su", "25",
                       "--seed1-done", "1677"]) == 0
