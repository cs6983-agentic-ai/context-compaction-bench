"""Gates G1/G2/G3 (spec §10, §11; PREREG §9): table-driven tests of every branch."""
import csv
import gzip
import json

import pytest

from harness import gates
from harness.gates import (FAIL, MISSING, PASS, WARN, G1Params, G2Params, G3Params, PilotResult,
                           gate_g1, gate_g2, gate_g3)


def smoke(parse=0.0, error=0.0, su=20.0, n=20, empty=0, model="hosted_vllm/m",
          empty_calls=0, calls=400):
    agent_error = round(error * n)
    return {"n_episodes": n, "agent_calls": 400, "parse_failure_rate": parse,
            "agent_error_rate": agent_error / n,
            "agent_calls_traced": calls, "agent_empty_calls": empty_calls,
            "agent_empty_replies": empty_calls,
            "agent_empty_rate": empty_calls / calls if calls else None,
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
    ("9b empty calls fail -> 8b", {"qwen3.5-9b": smoke(empty_calls=13), "qwen3-8b": OK}, 84, PASS, "qwen3-8b"),
    ("9b empty calls at the limit pass", {"qwen3.5-9b": smoke(empty_calls=12), "qwen3-8b": OK}, 84, PASS, "qwen3.5-9b"),
    # PREREG §9.1 gates the per-call empty rate, not episode endings
    ("9b episode errors do not gate", {"qwen3.5-9b": smoke(error=0.05, empty=1), "qwen3-8b": OK}, 84, PASS, "qwen3.5-9b"),
    ("9b missing empty rate -> 8b", {"qwen3.5-9b": smoke(calls=0), "qwen3-8b": OK}, 84, PASS, "qwen3-8b"),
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


def test_g1_episode_error_rate_is_reported_not_gated():
    s = smoke(error=0.05, empty=1)                   # (1 + 1) / 20 episodes
    assert gates.agent_error_episode_rate(s) == pytest.approx(0.10)
    d = gate_g1({"qwen3-8b": s}, 84)
    assert d.outcome == PASS
    assert d.inputs["smoke"]["qwen3-8b"]["agent_error_episode_rate"] == pytest.approx(0.10)
    del s["terminations"]
    s["agent_error_rate"] = 0.04                     # old smoke_summary field
    assert gates.agent_error_episode_rate(s) == 0.04


def test_g1_empty_rate_without_traces_or_field_is_missing():
    s = smoke()
    for k in ("agent_empty_rate", "agent_calls_traced", "agent_empty_calls"):
        del s[k]
    d = gate_g1({"qwen3-8b": s}, 84)
    assert d.outcome == FAIL
    assert [c.result for c in d.checks if "empty" in c.name] == [MISSING]


# --------------------------------------------------------------------------- #
# Empty-reply rate from traces (PREREG §9.1)
# --------------------------------------------------------------------------- #
def mc(retry_usage=(), **kw):
    """A model_call record whose discarded empty replies are `retry_usage` entries."""
    return {"kind": "model_call", "prompt_tokens": 100, "completion_tokens": 10,
            "retries": len(retry_usage),
            "retry_usage": [{"prompt_tokens": 100, "completion_tokens": u} for u in retry_usage],
            "error": None, **kw}


def write_trace(path, calls, end=True):
    recs = [{"kind": "meta", "schema": 1}] + calls
    if end:
        recs.append({"kind": "end", "model_calls": len(calls)})
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in recs))


def test_empty_counts_ten_calls_one_empty_reply():
    calls = [mc() for _ in range(9)] + [mc(retry_usage=[0])]
    c = gates.empty_reply_counts([{"kind": "meta"}] + calls + [{"kind": "end"}])
    assert c == {"agent_calls_traced": 10, "agent_empty_calls": 1, "agent_empty_replies": 1}


def test_empty_rate_counts_calls_not_replies(tmp_path):
    # 10 agent calls (model_call records) over 2 episodes:
    #   one call: 1 empty reply, then a real one          -> 1 empty call, 1 empty reply
    #   one call: 2 empty replies, then a real one        -> 1 empty call, 2 empty replies
    #   one call: 3 empty replies (all attempts), ends the episode as agent_empty;
    #             agent.py lists the last one in retry_usage too -> 1 empty call, 3 replies
    #   seven calls with a real first reply
    ep = tmp_path / "episodes"
    write_trace(ep / "a.trace.jsonl.gz", [mc(), mc([0]), mc(), mc([5, 0]), mc()])
    write_trace(ep / "b.trace.jsonl.gz",
                [mc(), mc(), mc(), mc(),
                 mc([0, 0, 0], retries=2, error="agent_empty", prompt_tokens=None,
                    completion_tokens=None)])
    s = gates.empty_reply_stats(ep)
    assert s["agent_calls_traced"] == 10
    assert s["agent_empty_calls"] == 3
    assert s["agent_empty_replies"] == 6
    assert s["agent_empty_rate"] == pytest.approx(0.30)
    assert s["traced_episodes"] == 2


def test_empty_rate_reads_retries_when_retry_usage_is_absent(tmp_path):
    # traces written before D37 carry `retries` (attempt index of the last request) only
    old = lambda **kw: {k: v for k, v in mc(**kw).items() if k != "retry_usage"}  # noqa: E731
    ep = tmp_path / "episodes"
    write_trace(ep / "a.trace.jsonl.gz",
                [old(), old(retries=1), old(retries=2), old(retries=2, error="agent_empty"),
                 old(error="InfraError")])
    s = gates.empty_reply_stats(ep)
    assert (s["agent_calls_traced"], s["agent_empty_calls"]) == (5, 3)
    assert s["agent_empty_replies"] is None          # not recoverable without retry_usage


def test_empty_rate_skips_partial_traces_and_other_files(tmp_path):
    ep = tmp_path / "episodes"
    write_trace(ep / "a.trace.jsonl.gz", [mc(), mc([0])])
    write_trace(ep / "b.trace.jsonl.gz.partial", [mc([0]), mc([0])], end=False)
    (ep / "a.sim.json.gz").write_bytes(b"")
    write_trace(ep / "infra" / "c.trace.jsonl.gz", [mc([0])])   # set aside, re-run
    s = gates.empty_reply_stats(ep)
    assert (s["agent_calls_traced"], s["agent_empty_calls"], s["traced_episodes"]) == (2, 1, 1)


def test_empty_rate_without_traces(tmp_path):
    assert gates.empty_reply_stats(tmp_path / "nope") is None
    (tmp_path / "episodes").mkdir()
    assert gates.empty_reply_stats(tmp_path / "episodes") is None


def test_load_smokes_computes_the_empty_rate_from_the_episodes_dir(tmp_path):
    # an older smoke.py wrote no per-call empty rate: G1 reads <summary dir>/episodes/
    d = tmp_path / "qwen3-8b"
    old = smoke(model="hosted_vllm/qwen3-8b")
    for k in ("agent_empty_rate", "agent_calls_traced", "agent_empty_calls",
              "agent_empty_replies"):
        del old[k]
    d.mkdir()
    (d / "smoke_summary.json").write_text(json.dumps(old))
    write_trace(d / "episodes" / "a.trace.jsonl.gz", [mc() for _ in range(9)] + [mc([0])])
    s = gates.load_smokes([str(d / "smoke_summary.json")])["qwen3-8b"]
    assert s["agent_empty_rate"] == pytest.approx(0.10)
    assert s["agent_empty_rate_source"] == "traces"
    dec = gate_g1({"qwen3-8b": s}, 84)
    assert dec.outcome == FAIL                       # 10% > 3%
    chk = next(c for c in dec.checks if "empty" in c.name)
    assert chk.value == pytest.approx(0.10) and chk.result == FAIL
    assert "1/10 calls" in chk.note


def test_g1_thresholds_are_parameters():
    s = {"qwen3.5-9b": smoke(parse=0.03)}
    assert gate_g1(s, 84).outcome == FAIL
    assert gate_g1(s, 84, G1Params(max_parse_failure_rate=0.05)).outcome == PASS


# --------------------------------------------------------------------------- #
# G2
# --------------------------------------------------------------------------- #
def canary(**kw):
    return {"n_done": 13, "crashes": 0, "summarizer_failures": 0,
            "summarizer_infra_failures": 0, "timeouts_by_condition": {}, **kw}


def pilot(**kw):
    base = dict(model="qwen3-8b", n_done=20, accuracy=0.55, firing_rate=0.95,
                request_share=0.9, pilot_su=0.4, terminations={"user_stop": 20}, crashes=0,
                balance=80.0, canary=canary())
    return PilotResult(**{**base, **kw})


# Tests use balance 120: pilot_su 0.4 / 20 x 3354 = 67.08 SU; x 1.25 = 83.85 <= 0.8 x 120 = 96
G2_CASES = [
    # id, overrides, outcome, failing check (prefix) or None, action text
    ("all pass", {}, PASS, None, "Submit seed 1"),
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
    # fp4-1ey.9 #6: a wall-clock timeout in the pilot blocks the sweep
    ("a pilot timeout", {"terminations": {"user_stop": 19, "timeout": 1},
                         "timeouts_by_condition": {"L0": 1}}, FAIL, "wall-clock timeouts",
     "per condition"),
    # fp4-1ey.9 #2: the canary block (13 conditions of core seed 1) must run clean
    ("no canary", {"canary": None}, FAIL, "canary", "CANARY=1"),
    ("canary incomplete", {"canary": canary(n_done=12)}, FAIL, "canary: episodes complete",
     "CANARY=1"),
    ("canary summarizer infra failure", {"canary": canary(summarizer_infra_failures=1,
                                                          summarizer_failures=1)},
     FAIL, "canary: summarizer infrastructure failures", "summarizer"),
    ("canary crash", {"canary": canary(crashes=1)}, FAIL, "canary: crashes", "diagnosed"),
    ("canary model-side summarizer failure warns", {"canary": canary(summarizer_failures=2)},
     PASS, None, "Advisory: canary: summarizer failures"),
    ("canary timeout warns", {"canary": canary(timeouts_by_condition={"L3@0.3": 1})}, PASS,
     None, "Advisory: canary: wall-clock timeouts"),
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


def test_g2_projection_and_timeouts_per_condition():
    d = gate_g2(pilot(balance=120.0, terminations={"user_stop": 18, "timeout": 2},
                      timeouts_by_condition={"L0": 2},
                      canary=canary(timeouts_by_condition={"L3@0.3": 1, "L4@0.7": 1})))
    assert d.inputs["projected_sweep_su"] == pytest.approx(0.4 / 20 * 3354)
    timeout = next(c for c in d.checks if c.name.startswith("wall-clock timeouts"))
    assert timeout.result == FAIL and timeout.value == 2 and timeout.draft
    assert "L0: 2" in timeout.note and "10.0%" in timeout.note
    ct = next(c for c in d.checks if c.name.startswith("canary: wall-clock"))
    assert ct.result == WARN and "L3@0.3: 1" in ct.note and "L4@0.7: 1" in ct.note
    assert "| wall-clock timeouts" in gates.to_markdown(d)


def test_g2_canary_can_be_waived_by_parameter():
    assert gate_g2(pilot(balance=120.0, canary=None),
                   G2Params(require_canary=False)).outcome == PASS


def test_g2_draft_marks_only_values_prereg_does_not_fix():
    d = gate_g2(pilot(balance=120.0))
    drafts = {c.name.split(" (")[0] for c in d.checks if c.draft}
    assert drafts == {"wall-clock timeouts", "canary: episodes complete",
                      "canary: summarizer infrastructure failures", "canary: crashes",
                      "canary: summarizer failures", "canary: wall-clock timeouts"}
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
    assert "| request before first fire (request_any) | 90.0% | ≥ 80.0% | PASS |" in md
    assert "| wall-clock timeouts (1200 s) † | 0 (rate 0.0%; by condition: none) | ≤ 0 | PASS |" in md
    assert "† Threshold not fixed by the approved PREREG.md" in md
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
    _canary_dir(run / "canary")
    return run


def _canary_dir(d, n=13, infra=0, failed=0, statuses=None):
    """A canary run: n complete traces (summarizer_call records), runs/k1/attempts.csv."""
    conds = [("L0", 1.0)] + [(p, r) for p in ("L1", "L2", "L3", "L4") for r in (0.3, 0.5, 0.7)]
    ep = d / "episodes"
    ep.mkdir(parents=True)
    for i, (pol, r) in enumerate(conds[:n]):
        summ = []
        if pol in ("L3", "L4"):
            summ = [{"kind": "summarizer_call", "ok": True}]
            if i == 7 and failed:
                summ += [{"kind": "summarizer_call", "ok": False, "infra": False}] * failed
            if i == 8 and infra:
                summ += [{"kind": "summarizer_call", "ok": False, "infra": True}] * infra
        write_trace(ep / f"airline_7_{pol}_r{r}_s1.trace.jsonl.gz", summ)
    (d / "runs" / "k1").mkdir(parents=True)
    rows = statuses or [("airline_7_L0_r1.0_s1", "L0", "1.0", "done")]
    with open(d / "runs" / "k1" / "attempts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode_id", "policy", "r", "status"])
        w.writeheader()
        w.writerows(dict(zip(["episode_id", "policy", "r", "status"], row)) for row in rows)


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
    assert r.timeouts_by_condition == {"L0": 1}
    assert r.canary["n_done"] == 13 and r.canary["crashes"] == 0
    assert gates.load_pilot(run, 120.0, pilot_su=0.2).pilot_su == 0.2


def test_load_canary_counts_summarizer_failures_crashes_and_timeouts(tmp_path):
    d = tmp_path / "canary"
    _canary_dir(d, n=12, infra=2, failed=1, statuses=[
        ("airline_7_L3_r0.3_s1", "L3", "0.3", "timeout"),
        ("airline_7_L1_r0.5_s1", "L1", "0.5", "exception"),
        ("airline_7_L1_r0.5_s1", "L1", "0.5", "retryable")])
    c = gates.load_canary(d)
    assert c["n_done"] == 12
    assert (c["summarizer_failures"], c["summarizer_infra_failures"]) == (3, 2)
    assert c["crashes"] == 1
    assert c["timeouts_by_condition"] == {"L3@0.3": 1}
    assert gates.load_canary(tmp_path / "none") is None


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


# --------------------------------------------------------------------------- #
# G1 with a partial smoke summary (harness/smoke.py stopped by `timeout`)
# --------------------------------------------------------------------------- #
def partial_smoke(done, planned=20, **kw):
    s = smoke(n=done, **kw)
    s.update(partial=True, n_completed=done, n_planned=planned, stopped_by="SIGTERM")
    return s


def test_g1_partial_smoke_with_enough_episodes_still_projects():
    dec = gate_g1({"qwen3.5-9b": partial_smoke(14)}, 84)
    assert dec.outcome == PASS
    chk = next(c for c in dec.checks if "completed episodes" in c.name)
    assert chk.result == PASS and chk.value == 14 and chk.draft
    assert "partial" in chk.note and "14/20" in chk.note
    budget = next(c for c in dec.checks if "projected sweep SU (agent" in c.name)
    assert "partial" in budget.note
    assert dec.inputs["smoke"]["qwen3.5-9b"]["partial"] is True
    assert "partial" in gates.to_markdown(dec)


def test_g1_partial_smoke_below_minimum_fails_that_model():
    dec = gate_g1({"qwen3.5-9b": partial_smoke(9), "qwen3-8b": OK}, 84)
    assert "qwen3-8b" in dec.decision
    chk = next(c for c in dec.checks if c.name.startswith("qwen3.5-9b: smoke completed"))
    assert chk.result == FAIL
    assert gate_g1({"qwen3.5-9b": partial_smoke(9)}, 84,
                   G1Params(min_smoke_episodes=5)).outcome == PASS


def test_g1_complete_smoke_has_no_completeness_check():
    dec = gate_g1({"qwen3.5-9b": {**OK, "partial": False, "n_completed": 20,
                                  "n_planned": 20}}, 84)
    assert not any("completed episodes" in c.name for c in dec.checks)


def test_load_smokes_accepts_a_partial_summary(tmp_path):
    d = tmp_path / "qwen3-8b"
    d.mkdir()
    (d / "smoke_summary.json").write_text(json.dumps(partial_smoke(12, model="hosted_vllm/qwen3-8b")))
    s = gates.load_smokes([str(d / "smoke_summary.json")])["qwen3-8b"]
    assert s["partial"] is True and s["n_completed"] == 12
