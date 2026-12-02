"""Missing-write mechanism coding (analysis/annotate/mechanism.py; fp4-35k.35): sampler,
blind packets, sheet validation, κ, adjudication and shares, on synthetic data only."""

import csv
import math
from collections import Counter

import pytest

from analysis.annotate import __main__ as cli
from analysis.annotate import annotate as an
from analysis.annotate import mechanism as m
from analysis.study.exclusions import Exclusions

EVIL = '<script>alert("x")</script>&'


# --------------------------------------------------------------------------- #
# Sampler
# --------------------------------------------------------------------------- #
def test_cell_quotas_balance_domains_and_policies():
    q = m.cell_quotas()
    assert sum(q.values()) == 60
    for d in m.DOMAINS:
        assert sum(v for (dd, _), v in q.items() if dd == d) == 30
    for p in m.MAIN_POLICIES:
        assert sum(v for (_, pp), v in q.items() if pp == p) == 15
    assert set(q.values()) == {7, 8}
    assert m.contrast_quotas() == {("airline", "L0"): 5, ("retail", "L0"): 5}


def _ep(domain, policy, task, seed=1, n_missing=1, r="0.5"):
    rr = "" if policy == "L0" else r
    return {
        "episode_id": f"{domain}_{task}_{policy}_r{rr or '1.0'}_s{seed}",
        "domain": domain,
        "task": str(task),
        "seed": str(seed),
        "policy": policy,
        "r": rr,
        "termination": "user_stop",
        "n_missing": str(n_missing),
    }


def _pool(n_cell=20, short=None):
    short = short or {}
    rows = []
    for d in m.DOMAINS:
        for p in m.MAIN_POLICIES + ("L0",):
            for t in range(short.get((d, p), n_cell)):
                rows.append(_ep(d, p, t))
    return rows


def test_draw_meets_quotas_is_deterministic_and_weights():
    pool = _pool()
    eps, cells = m.draw(pool, seed=7)
    again, _ = m.draw(list(reversed(pool)), seed=7)
    assert [e["episode_id"] for e in eps] == [e["episode_id"] for e in again]
    assert [e["episode_id"] for e in m.draw(pool, seed=8)[0]] != [e["episode_id"] for e in eps]
    assert len(eps) == 70 and len({e["episode_id"] for e in eps}) == 70
    assert [e["packet_id"] for e in eps] == [f"E{i:02d}" for i in range(1, 71)]
    got = Counter((e["domain"], e["policy"]) for e in eps)
    assert got == Counter({**m.cell_quotas(), **m.contrast_quotas()})
    assert Counter(e["stratum"] for e in eps) == {"main": 60, "contrast": 10}
    e = next(e for e in eps if (e["domain"], e["policy"]) == ("airline", "L1"))
    assert e["cell_population"] == 20 and e["cell_sample"] == 8 and e["weight"] == 20 / 8
    assert cells[("airline", "L1")] == {"quota": 8, "available": 20, "drawn": 8}


def test_draw_moves_a_shortfall_within_the_domain_only():
    pool = _pool(short={("airline", "L3"): 3, ("airline", "L0"): 2})
    eps, cells = m.draw(pool, seed=1)
    air = Counter(e["policy"] for e in eps if e["domain"] == "airline")
    assert air["L3"] == 3 and sum(air[p] for p in m.MAIN_POLICIES) == 30
    assert air["L0"] == 2  # contrast never borrows from main
    assert sum(1 for e in eps if e["domain"] == "retail" and e["policy"] != "L0") == 30
    assert cells[("airline", "L3")]["drawn"] == 3


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)


def test_population_drops_exclusions_and_episodes_without_missing_writes(tmp_path):
    rows = [
        _ep("retail", "L1", 5, seed=1),
        _ep("retail", "L1", 5, seed=2),
        _ep("retail", "L2", 6, seed=1, n_missing=0),
        _ep("airline", "L3", 7, seed=1),
    ]
    _write(tmp_path / "run" / "eval" / "episodes.csv", rows)
    excl = Exclusions(
        ({"domain": "retail", "task": "5", "rule": "A2", "scope": "block", "seed": 1},), "x", "y"
    )
    pop = m.population([tmp_path / "run"], excl)
    assert [r["episode_id"] for r in pop] == ["airline_7_L3_r0.5_s1", "retail_5_L1_r0.5_s2"]
    assert pop[0]["run"] == str(tmp_path / "run")


def test_missing_writes_one_item_per_missing_gold_write():
    ep = dict(_ep("retail", "L1", 5, n_missing=2), packet_id="E03")
    gold = {
        ep["episode_id"]: [
            {
                "gold_index": "1",
                "label": "missing",
                "tool": "t1",
                "primary_key": "order_id",
                "primary_value": "#W2",
            },
            {
                "gold_index": "0",
                "label": "correct",
                "tool": "t0",
                "primary_key": "order_id",
                "primary_value": "#W1",
            },
            {
                "gold_index": "2",
                "label": "missing",
                "tool": "t2",
                "primary_key": "order_id",
                "primary_value": "#W3",
            },
        ]
    }
    items = m.missing_writes([ep], gold)
    assert [i["item_id"] for i in items] == ["E03-1", "E03-2"]
    assert items[0]["packet"] == "packets/E03.html" and items[0]["record"] == "order_id = #W2"
    with pytest.raises(ValueError, match="missing gold writes"):
        m.missing_writes([dict(ep, n_missing="3")], gold)


# --------------------------------------------------------------------------- #
# Packets
# --------------------------------------------------------------------------- #
def _episode():
    history = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "p1",
                    "function": {"name": "get_order_details", "arguments": '{"order_id": "#W77"}'},
                }
            ],
        },
        {
            "role": "tool",
            "name": "get_order_details",
            "tool_call_id": "p1",
            "content": '{"order_id": "#W77", "note": "' + EVIL.replace('"', "'") + '"}',
        },
        {"role": "assistant", "content": "Hi, thank you for calling our support line."},
        {"role": "user", "content": "Please cancel order #W77, reason " + EVIL},
        {
            "role": "assistant",
            "content": "Let me look.",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {"name": "get_order_details", "arguments": '{"order_id": "#W77"}'},
                }
            ],
        },
        {"role": "tool", "name": "get_order_details", "tool_call_id": "c1", "content": "{}"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c2",
                    "function": {
                        "name": "cancel_pending_order",
                        "arguments": '{"order_id": "#W12"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "name": "cancel_pending_order",
            "tool_call_id": "c2",
            "content": "Error: wrong",
        },
        {"role": "user", "content": "###STOP###"},
    ]
    records = [
        {
            "kind": "meta",
            "episode_id": "retail_9_L3_r0.3_s2",
            "preload_msgs": 2,
            "B": 4000,
            "config": {"policy": "L3", "r": 0.3, "domain": "retail", "task_id": "9"},
        },
        {
            "kind": "model_call",
            "call": 1,
            "history_len": 4,
            "stub": False,
            "finish_reason": "tool_calls",
        },
        {
            "kind": "compaction",
            "call": 2,
            "event": {"policy": "L3", "rule": "summarize", "summarized": [0, 1, 2, 3]},
            "snapshot": {
                "history_len": 6,
                "view_idx": [4, 5],
                "masked": {},
                "summary": "CUSTOMER_REQUEST: cancel " + EVIL,
            },
        },
        {
            "kind": "model_call",
            "call": 2,
            "history_len": 6,
            "stub": True,
            "finish_reason": "length",
        },
        {"kind": "end", "termination": "user_stop"},
    ]
    gold = [
        {
            "gold_index": "0",
            "label": "missing",
            "tool": "cancel_pending_order",
            "primary_key": "order_id",
            "primary_value": "#W77",
        },
        {
            "gold_index": "1",
            "label": "correct",
            "tool": "modify_x",
            "primary_key": "order_id",
            "primary_value": "#W5",
        },
    ]
    leaves = [
        {"gold_index": "0", "leaf": "order_id", "gold_value": '"#W77"', "low_info": "False"},
        {
            "gold_index": "0",
            "leaf": "reason",
            "gold_value": '"no longer needed"',
            "low_info": "True",
        },
    ]
    writes = [
        {
            "message_index": "6",
            "tool": "cancel_pending_order",
            "primary_key": "order_id",
            "primary_value": "#W12",
            "arguments": '{"order_id": "#W12"}',
            "error": "True",
            "label": "error",
        }
    ]
    ep = {
        "packet_id": "E05",
        "domain": "retail",
        "task": "9",
        "termination": "user_stop",
        "episode_id": "retail_9_L3_r0.3_s2",
        "policy": "L3",
        "r": "0.3",
        "seed": "2",
    }
    return ep, records, history, gold, leaves, writes


def _packet():
    ep, records, history, gold, leaves, writes = _episode()
    return m.packet(
        ep, records, history, gold, leaves, writes, [("Reason for call", "cancel " + EVIL)]
    )


def test_packet_is_blind_to_the_condition():
    page = _packet()
    for leak in ("retail_9_L3", "L3", "policy", "summarize", "r=0.3", "0.3", "4000", "seed"):
        assert leak not in page, leak


def test_packet_escapes_everything_and_is_self_contained():
    page = _packet()
    assert "<script" not in page.lower() and "&lt;script&gt;" in page
    assert "http" not in page


def test_packet_marks_missing_write_compaction_stub_writes_and_repeats():
    page = _packet()
    assert (
        'id="item-E05-0"' in page
        and "E05-1" not in page.split('id="ending"')[0].split("Other gold writes")[0]
    )
    assert "<mark>#W77</mark>" in page  # record id highlighted
    assert "no longer needed" in page  # low-info leaf listed in the box
    assert "hidden from call 2" in page and page.count("hidden from call 2") == 4
    assert "Compaction before call 2" in page and "#0-3" in page
    assert "CUSTOMER_REQUEST: cancel" in page  # the summary the agent saw
    assert "stub view" in page and "reply cut at length cap" in page
    assert "<b>WRITE </b>" in page and "repeat of the call in #0" in page
    assert "preloaded read" in page and "agent (fixed greeting)" in page
    assert "the customer ended the conversation" in page
    assert "error" in page.split('id="agent-writes"')[1].split('id="transcript"')[0]


def test_hidden_from_counts_drops_masks_and_summaries_once():
    recs = [
        {
            "kind": "compaction",
            "call": 3,
            "snapshot": {"history_len": 5, "view_idx": [2, 3, 4], "masked": {"3": "[x]"}},
        },
        {
            "kind": "compaction",
            "call": 6,
            "snapshot": {"history_len": 8, "view_idx": [4, 5, 6, 7], "masked": {}},
        },
    ]
    assert m.hidden_from(recs) == {0: 3, 1: 3, 3: 3, 2: 6}


# --------------------------------------------------------------------------- #
# Sheets, κ, adjudication, shares
# --------------------------------------------------------------------------- #
def test_norm_code_accepts_names_numbers_and_spacing():
    assert m.norm_code("Lost request") == "lost-request"
    assert m.norm_code(" relookup_loop ") == "relookup-loop"
    assert m.norm_code("4") == "lost-request"
    assert m.norm_code("other (describe)") == "other"
    assert m.norm_code("") == ""


def test_codebook_defines_every_code():
    text = m.CODEBOOK.read_text(encoding="utf-8")
    for i, c in enumerate(m.CODE_LIST, start=1):
        assert f"| {i} | `{c}` |" in text, c


KEY = [  # item, stratum, domain, policy, weight
    ("E01-0", "main", "airline", "L1", 10.0),
    ("E01-1", "main", "airline", "L1", 10.0),
    ("E02-0", "main", "airline", "L2", 2.0),
    ("E03-0", "main", "retail", "L1", 4.0),
    ("E04-0", "main", "retail", "L3", 4.0),
    ("E05-0", "contrast", "retail", "L0", 9.0),
]


def _key(path):
    rows = [
        {c: "" for c in m.KEY_COLUMNS}
        | {
            "item_id": i,
            "stratum": s,
            "domain": d,
            "policy": p,
            "weight": w,
            "packet_id": i.split("-")[0],
        }
        for i, s, d, p, w in KEY
    ]
    an.write_csv(path, m.KEY_COLUMNS, rows)
    return path


def _sheet(path, codes, secondary=None, notes=None):
    rows = [
        {
            "item_id": i,
            "packet": f"packets/{i[:3]}.html",
            "primary_code": c,
            "secondary_code": (secondary or {}).get(i, ""),
            "notes": (notes or {}).get(i, ""),
        }
        for (i, *_), c in zip(KEY, codes)
    ]
    an.write_csv(path, m.SHEET_COLUMNS, rows)
    return path


A = ["lost-request", "lost-request", "relookup-loop", "stop-at-confirm", "user-ended", "refused"]
B = [
    "lost-request",
    "relookup-loop",
    "relookup-loop",
    "stop-at-confirm",
    "stop-at-confirm",
    "refused",
]


def test_read_sheet_rejects_bad_rows(tmp_path):
    p = _sheet(
        tmp_path / "s.csv",
        ["nonsense", "", "other", "4", "lost-request", "1"],
        secondary={"E05-0": "1"},
    )
    with pytest.raises(ValueError) as e:
        m.read_sheet(p)
    msg = str(e.value)
    assert "E01-0 primary_code='nonsense'" in msg and "E01-1 primary_code=''" in msg
    assert "E02-0 'other' needs a description" in msg
    assert "E05-0 secondary_code equals primary_code" in msg
    assert "E03-0" not in msg and "E04-0" not in msg


def test_kappa_adjudication_and_shares(tmp_path):
    key = _key(tmp_path / "key.csv")
    a = _sheet(tmp_path / "mechanism_aa.csv", A, secondary={"E01-0": "relookup loop"})
    b = _sheet(tmp_path / "mechanism_bb.csv", B)
    s = m.run([a, b], key, tmp_path / "out")
    assert s["raters"] == ["aa", "bb"] and s["n_items"] == 6 and s["n_disagreements"] == 2
    assert not s["final"]  # disagreements left open
    # κ by hand: po = 4/6; marginals aa {lost 2, loop 1, stop 1, ended 1, refused 1},
    # bb {lost 1, loop 2, stop 2, refused 1}; pe = (2*1 + 1*2 + 1*2 + 1*0 + 1*1) / 36 = 7/36
    po, pe = 4 / 6, 7 / 36
    assert math.isclose(s["kappa_primary"], round((po - pe) / (1 - pe), 4))
    k = an.read_csv(tmp_path / "out" / "kappa.csv")
    subsets = {r["subset"] for r in k}
    assert subsets == {"all", "L1-L4", "L0"}
    assert not any(r["category"] == "declared-done" for r in k)  # used by neither rater
    adj = an.read_csv(tmp_path / "out" / "adjudication.csv")
    assert [r["item_id"] for r in adj] == ["E01-1", "E04-0"]
    assert (
        adj[0]["aa_primary_code"] == "lost-request" and adj[0]["bb_primary_code"] == "relookup-loop"
    )
    assert "adjudicated_primary_code" in adj[0]
    sh = an.read_csv(tmp_path / "out" / "shares.csv")
    assert {r["source"] for r in sh} == {"aa", "bb"}

    for r in adj:
        r["adjudicated_primary_code"] = "relookup-loop" if r["item_id"] == "E01-1" else "5"
    an.write_csv(tmp_path / "adj.csv", list(adj[0]), adj)
    s2 = m.run([a, b], key, tmp_path / "out2", adjudicated=tmp_path / "adj.csv")
    assert s2["final"]
    fin = [r for r in s2["share_rows"] if r["source"] == "final"]

    def share(domain, policy, code):
        return next(
            r["share"]
            for r in fin
            if (r["domain"], r["policy"], r["code"]) == (domain, policy, code)
        )

    assert share("airline", "L1", "lost-request") == 0.5  # raw cell share
    # airline L1-L4 pooled, weighted: lost 10, loop 10 + 2 → 10/22
    assert share("airline", "L1-L4", "lost-request") == round(10 / 22, 4)
    # both domains, L1-L4: lost 10, loop 12, stop 4, (E04 adjudicated to loop) loop 16
    assert share("both", "L1-L4", "relookup-loop") == round(16 / 30, 4)
    assert share("both", "L0", "refused") == 1.0
    assert "lost-request" in m.shares_table(s2["share_rows"])


def test_final_codes_requires_every_disagreement_adjudicated(tmp_path):
    key = _key(tmp_path / "key.csv")
    sheets, _ = m.load(
        [_sheet(tmp_path / "a.csv", A), _sheet(tmp_path / "b.csv", B)], key, names=["a", "b"]
    )
    with pytest.raises(ValueError, match="E01-1, E04-0"):
        m.final_codes(sheets)


def test_load_rejects_sheets_that_do_not_match_the_key(tmp_path):
    key = _key(tmp_path / "key.csv")
    a = _sheet(tmp_path / "a.csv", A)
    rows = an.read_csv(a)[:-1]
    an.write_csv(tmp_path / "b.csv", m.SHEET_COLUMNS, rows)
    with pytest.raises(ValueError, match="missing \\['E05-0'\\]"):
        m.load([a, tmp_path / "b.csv"], key)
    with pytest.raises(ValueError, match="must differ"):
        m.load([a, a], key)


def test_cli_mechanism_kappa(tmp_path, capsys):
    key = _key(tmp_path / "key.csv")
    a = _sheet(tmp_path / "mechanism_aa.csv", A)
    b = _sheet(tmp_path / "mechanism_bb.csv", A)  # perfect agreement
    assert (
        cli.main(
            [
                "mechanism",
                "kappa",
                "--labels",
                str(a),
                str(b),
                "--key",
                str(key),
                "--out",
                str(tmp_path / "o"),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "EXPLORATORY" in out and "κ(primary) = 1.0" in out and "0 to adjudicate" in out
    assert (tmp_path / "o" / "summary.json").exists()


def test_write_key_dir_is_private(tmp_path):
    src = tmp_path / "key.csv"
    src.write_text("item_id\nE01-0\n")
    digest = m.write_key_dir(src, tmp_path / "keys" / "mech")
    assert digest == m.sha256(src)
    assert (tmp_path / "keys" / "mech").stat().st_mode & 0o777 == 0o700
    assert (tmp_path / "keys" / "mech" / "key.csv").stat().st_mode & 0o777 == 0o600
