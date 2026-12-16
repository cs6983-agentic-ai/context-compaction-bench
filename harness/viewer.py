"""Trace -> one self-contained HTML page per episode (spec §5 viewer.py, §6.7, §8).

Usage: python -m harness.viewer <id>.trace.jsonl.gz [--sim <id>.sim.json.gz] [-o out.html]
Without -o the page is written as <id>.trace.html next to the trace (regenerated, never
committed). Without --sim the sibling <id>.sim.json.gz is used when it exists.

Sections: #episode header; #sparkline (view tokens per call, inline SVG: the sawtooth);
#timeline (one row per model call); #compactions (one article per round: stats, summary
block, the context before and after side by side); #writes (gold-write labels); #records
(the raw trace).

Inline CSS only, no JS, no external assets; light and dark via prefers-color-scheme. Every
trace or sim string is HTML-escaped. The output is a pure function of the inputs.
"""

import argparse
import html
import json
import os

from harness import tokens
from harness.context_manager import SUMMARY_SEP
from harness.evaluation.measures import history_dicts, reconstruct_view
from harness.trace import read_trace

PREVIEW = 240  # characters of a message shown before folding the rest
STATUS = {
    "kept": "kept",
    "dropped": "dropped",
    "masked": "masked",
    "was-masked": "masked earlier",
    "summarized": "summarized",
    "stub": "user-query stub",
    "summary": "summary block",
}

CSS = """
:root{--bg:#fff;--fg:#1d1f23;--muted:#62666d;--line:#d9dbe0;--panel:#f6f7f9;--accent:#2a78d6;
--budget:#c0392b;--target:#1baf7a;--drop:#fbe3e1;--mask:#fdf0d2;--sum:#dcebfb;--stub:#ece3fa;
--summary:#d9f2e7;--ok:#1b7f4c;--warn:#a86a00;--bad:#b3261e}
@media (prefers-color-scheme: dark){:root{--bg:#16181c;--fg:#e6e7ea;--muted:#a0a4ab;
--line:#33363d;--panel:#1f2227;--accent:#6aa7ef;--budget:#ef7b6f;--target:#45d39d;
--drop:#4a2421;--mask:#47391a;--sum:#1d3550;--stub:#36294d;--summary:#1d3d31;
--ok:#5fd39a;--warn:#f0b54a;--bad:#ff8a80}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,
sans-serif;margin:0 auto;max-width:1400px;padding:16px}
h1{font-size:20px;margin:0 0 8px}h2{font-size:17px;border-bottom:1px solid var(--line);
padding-bottom:4px;margin-top:28px}h3{font-size:15px;margin:0 0 8px}
a{color:var(--accent)}code,pre{font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace}
pre{white-space:pre-wrap;word-break:break-word;margin:0}
table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid var(--line);
padding:3px 6px;text-align:left;vertical-align:top}th{color:var(--muted);font-weight:600}
dl.kv{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:4px 16px;
margin:0}dl.kv div{display:flex;gap:6px}dt{color:var(--muted)}dd{margin:0;font-weight:600;
overflow-wrap:anywhere}
article.round{background:var(--panel);border:1px solid var(--line);border-radius:6px;
padding:12px;margin:12px 0}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:10px}
@media (max-width:900px){.pair{grid-template-columns:1fr}}
tr.dropped{background:var(--drop)}tr.masked,tr.was-masked{background:var(--mask)}
tr.was-masked{opacity:.75}tr.summarized{background:var(--sum)}tr.stub{background:var(--stub)}
tr.summary{background:var(--summary)}tr.compacted{font-weight:600}
.badge{border-radius:4px;padding:0 5px;font-size:12px;border:1px solid currentColor}
.correct{color:var(--ok)}.wrong-argument,.extra{color:var(--warn)}
.missing,.error,.unanswered{color:var(--bad)}
.legend span{display:inline-block;padding:1px 6px;margin-right:6px;border-radius:3px}
svg text{fill:var(--muted);font-size:11px}
svg .tokens{fill:none;stroke:var(--accent);stroke-width:2}
svg .budget{stroke:var(--budget);stroke-dasharray:6 4}svg .target{stroke:var(--target);
stroke-dasharray:3 3}svg .axis{stroke:var(--line)}svg .drop{fill:var(--budget)}
.muted{color:var(--muted)}
"""


def _e(x) -> str:
    return html.escape("" if x is None else str(x), quote=True)


def _v(x) -> str:
    """A value for a table cell: escaped, None as a dash, bools as yes/no."""
    if x is None:
        return "&#8212;"
    if isinstance(x, bool):
        return "yes" if x else "no"
    return _e(x)


def _kv(pairs) -> str:
    return (
        '<dl class="kv">'
        + "".join(f"<div><dt>{_e(k)}</dt><dd>{_v(v)}</dd></div>" for k, v in pairs)
        + "</dl>"
    )


def _first(records, kind) -> dict:
    return next((r for r in records if r.get("kind") == kind), {})


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
def _header(records) -> str:
    meta, end, early = _first(records, "meta"), _first(records, "end"), _first(records, "early_end")
    cfg = meta.get("config") or {}
    policy = cfg.get("policy")
    models = meta.get("models") or {}
    pairs = [
        ("episode", meta.get("episode_id")),
        ("domain", cfg.get("domain")),
        ("task", cfg.get("task_id")),
        ("policy", policy),
        ("r", None if policy == "L0" else cfg.get("r")),
        ("seed", meta.get("seed", cfg.get("seed"))),
        ("B", meta.get("B")),
        ("target r·B", meta.get("target")),
        ("agent model", models.get("agent")),
        ("user model", models.get("user")),
        ("summarizer", models.get("summarizer")),
        ("tokenizer", meta.get("tokenizer")),
        ("termination", end.get("termination")),
        ("reward", end.get("reward")),
        ("model calls", end.get("model_calls")),
        ("rounds", end.get("rounds")),
        ("stub inserts", end.get("stub_inserts")),
    ]
    if early:
        pairs.append(("early end", f"{early.get('label')}: {early.get('error')}"))
    title = f"{meta.get('episode_id') or 'episode'}"
    return (
        f'<section id="episode"><h1>Trace: {_e(title)}</h1>'
        + _kv([(k, v) for k, v in pairs if v is not None or k in ("reward", "termination")])
        + "</section>"
    )


def _total(call) -> int:
    return (call.get("view_tokens") or 0) + (call.get("summary_tokens") or 0)


def _sparkline(meta, calls, rounds) -> str:
    if not calls:
        return '<section id="sparkline"><h2>Tokens per call</h2><p class="muted">No model calls.</p></section>'
    by_call = {r["call"]: r["event"] for r in rounds}
    pts = []  # (x = call number, y = tokens, is the pre-round peak)
    for c in calls:
        ev = by_call.get(c["call"])
        if ev is not None:
            pts.append((c["call"], ev.get("tokens_before") or 0, True))
        pts.append((c["call"], _total(c), False))
    B, target = meta.get("B"), meta.get("target")
    ymax = max([y for _, y, _ in pts] + [B or 0, target or 0, 1]) * 1.08
    n = max(c["call"] for c in calls)
    W, H, L, R, T, BOT = 760, 180, 52, 12, 10, 24

    def X(x):
        return L + (W - L - R) * ((x - 1) / max(n - 1, 1))

    def Y(y):
        return T + (H - T - BOT) * (1 - y / ymax)

    out = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" '
        f'aria-label="view tokens per model call" xmlns="http://www.w3.org/2000/svg">',
        f'<line class="axis" x1="{L}" y1="{H - BOT}" x2="{W - R}" y2="{H - BOT}"/>',
    ]
    for cls, y, name in (("budget", B, "B"), ("target", target, "r·B")):
        if y:
            out.append(
                f'<line class="{cls}" x1="{L}" y1="{Y(y):.1f}" x2="{W - R}" y2="{Y(y):.1f}"/>'
                f'<text x="4" y="{Y(y) + 4:.1f}">{_e(name)} {y}</text>'
            )
    out.append(
        '<polyline class="tokens" points="'
        + " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y, _ in pts)
        + '"/>'
    )
    for x, y, peak in pts:
        if peak:
            out.append(
                f'<circle class="drop" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3">'
                f"<title>call {x}: {y} tokens before compaction</title></circle>"
            )
    out.append(
        f'<text x="{L}" y="{H - 6}">call 1</text>'
        f'<text x="{W - R - 50}" y="{H - 6}">call {n}</text></svg>'
    )
    return (
        '<section id="sparkline"><h2>Tokens per call</h2>'
        '<p class="muted">View tokens (plus the summary block) at each model call; at a '
        "compaction call the line drops from the logged tokens before the round to the "
        "tokens after it. Dashed: B and the target r·B.</p>" + "".join(out) + "</section>"
    )


def _timeline(calls, rounds, writes_by_call) -> str:
    by_call = {r["call"]: r["event"] for r in rounds}
    rows = []
    for c in calls:
        ev = by_call.get(c["call"])
        comp = (
            f'<a href="#round-{_e(ev.get("round"))}">round {_e(ev.get("round"))}</a>' if ev else ""
        )
        writes = "<br>".join(writes_by_call.get(c["call"], []))
        rows.append(
            f'<tr class="call{" compacted" if ev else ""}" id="call-{_e(c["call"])}">'
            f"<td>{_v(c['call'])}</td>"
            f"<td>{_v(c.get('history_len'))}</td><td>{_v(c.get('view_len'))}</td>"
            f"<td>{_v(c.get('view_tokens'))}</td><td>{_v(c.get('summary_tokens'))}</td>"
            f"<td>{_v(c.get('prompt_tokens'))}</td><td>{_v(c.get('completion_tokens'))}</td>"
            f"<td>{_v(c.get('finish_reason'))}</td><td>{_v(c.get('retries'))}</td>"
            f"<td>{_v(c.get('stub'))}</td><td>{_v(c.get('error'))}</td><td>{comp}</td>"
            f"<td>{writes}</td></tr>"
        )
    head = (
        "<tr><th>call</th><th>history</th><th>view msgs</th><th>view tokens</th>"
        "<th>summary tokens</th><th>prompt tokens</th><th>completion</th><th>finish</th>"
        "<th>retries</th><th>stub</th><th>error</th><th>compaction</th><th>writes</th></tr>"
    )
    return (
        f'<section id="timeline"><h2>Model calls ({len(calls)})</h2><table>{head}'
        + "".join(rows)
        + "</table></section>"
    )


def _msg_text(m) -> str:
    text = m.get("content") if isinstance(m.get("content"), str) else ""
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function", tc)
        text += ("\n" if text else "") + f"-> {fn.get('name')}({fn.get('arguments')})"
    return text


def _role(m) -> str:
    if m.get("_summary"):
        return "system"
    return f"tool: {m.get('name')}" if m.get("role") == "tool" else str(m.get("role"))


def _counts(view) -> list[int]:
    """Per-message tokens as the manager counts them: messages rendered in the chat format
    (tokens.render), the summary block as count_text(SUMMARY_SEP + block)."""
    rest = [m for m in view if not m.get("_summary")]
    counts = iter(tokens.count_text(s) for s in tokens.render(rest))
    return [
        tokens.count_text(SUMMARY_SEP + (m.get("content") or ""))
        if m.get("_summary")
        else next(counts)
        for m in view
    ]


def _view_table(view, status, side, logged) -> str:
    rows, counts = [], _counts(view)
    for m, n in zip(view, counts):
        st = status(m)
        text = _msg_text(m)
        cell = (
            f"<details><summary>{_e(text[:PREVIEW])}&#8230;</summary><pre>{_e(text)}</pre>"
            f"</details>"
            if len(text) > PREVIEW
            else f"<pre>{_e(text)}</pre>"
        )
        idx = m.get("_idx")
        rows.append(
            f'<tr class="msg {st}"><td>{_v(idx)}</td><td>{_e(_role(m))}</td>'
            f"<td>{n}</td><td>{_e(STATUS[st])}</td><td>{cell}</td></tr>"
        )
    title = "Before the round" if side == "before" else "After the round (what the model saw)"
    return (
        f'<div><h3>{title}: {len(view)} messages</h3><table class="view {side}">'
        "<tr><th>idx</th><th>role</th><th>tokens</th><th>status</th><th>content</th></tr>"
        + "".join(rows)
        + f'<tr><td colspan="2">total (logged {_v(logged)})</td>'
        f'<td class="total">{sum(counts)}</td><td colspan="2"></td></tr></table></div>'
    )


def _views(records, pos, history) -> str:
    """The context before and after the round at records[pos], via reconstruct_view on a
    probe model_call at the round's call and history length."""
    rec = records[pos]
    ev, snap = rec.get("event") or {}, rec["snapshot"]
    call = rec["call"]
    probe = {"kind": "model_call", "call": call, "history_len": snap["history_len"]}
    prior = [r for r in records[:pos] if r.get("kind") == "compaction"]
    before = reconstruct_view(prior + [probe], history, call)
    after = reconstruct_view(prior + [rec, probe], history, call)
    was = {int(k) for k in (prior[-1]["snapshot"]["masked"] if prior else {})}
    now = {int(k) for k in snap.get("masked") or {}}
    dropped, masked = set(ev.get("dropped") or []), set(ev.get("masked") or [])
    summarized = set(ev.get("summarized") or [])

    def status_before(m):
        i = m.get("_idx")
        return (
            "summary"
            if m.get("_summary")
            else "stub"
            if m.get("_stub")
            else "dropped"
            if i in dropped
            else "masked"
            if i in masked
            else "summarized"
            if i in summarized
            else "was-masked"
            if i in was
            else "kept"
        )

    def status_after(m):
        i = m.get("_idx")
        return (
            "summary"
            if m.get("_summary")
            else "stub"
            if m.get("_stub")
            else "masked"
            if i in masked
            else "was-masked"
            if i in now
            else "kept"
        )

    return (
        '<div class="pair">'
        + _view_table(before, status_before, "before", ev.get("tokens_before"))
        + _view_table(after, status_after, "after", ev.get("tokens_after"))
        + "</div>"
    )


def _round(rec, asks, views="") -> str:
    ev, snap = rec.get("event") or {}, rec.get("snapshot") or {}
    n = ev.get("round")
    pairs = [
        ("before call", rec.get("call")),
        ("policy", ev.get("policy")),
        ("rule", ev.get("rule")),
        ("B", ev.get("B")),
        ("target r·B", ev.get("target")),
        ("tokens before", ev.get("tokens_before")),
        ("tokens after", ev.get("tokens_after")),
        ("overshoot", ev.get("overshoot")),
        ("stub inserted", ev.get("stub")),
        ("history length", ev.get("history_len", snap.get("history_len"))),
        ("dropped (new)", len(ev.get("dropped") or [])),
        ("masked (new)", len(ev.get("masked") or [])),
        ("summarized (new)", len(ev.get("summarized") or [])),
        ("view after", f"{len(snap.get('view_idx') or [])} history messages"),
    ]
    for k in ("cap", "summary_tokens", "summary_attempts", "summary_cut", "summary_ok"):
        if k in ev:
            pairs.append((k.replace("_", " "), ev[k]))
    out = [
        f'<article class="round" id="round-{_e(n)}"><h3>Round {_e(n)} '
        f"&#8212; before model call {_e(rec.get('call'))}</h3>",
        _kv(pairs),
    ]
    for k in ("dropped", "masked", "summarized"):
        if ev.get(k):
            out.append(
                f"<p><b>{k}</b> history indices: <code>{_e(', '.join(map(str, ev[k])))}</code></p>"
            )
    if snap.get("summary") is not None:
        out.append(
            f'<h3>Summary block after the round</h3><pre class="summary-text">'
            f"{_e(snap['summary'])}</pre>"
        )
    for a in asks:
        out.append(
            f"<details><summary>summarizer request (attempt {_e(a.get('attempt'))}, "
            f"ok {_v(a.get('ok'))}, finish {_v(a.get('finish_reason'))})</summary>"
            f'<p class="muted">input</p><pre>{_e(a.get("input"))}</pre>'
            f'<p class="muted">output</p><pre>{_e(a.get("output"))}</pre></details>'
        )
    if views:
        out.append(views)
    out.append("</article>")
    return "".join(out)


LEGEND = (
    '<p class="legend">'
    + "".join(
        f'<span class="{c}" style="background:var(--{v})">{_e(STATUS[c])}</span>'
        for c, v in (
            ("dropped", "drop"),
            ("masked", "mask"),
            ("summarized", "sum"),
            ("stub", "stub"),
            ("summary", "summary"),
        )
    )
    + "</p>"
)


def _compactions(records, history=None, tokenizer=None) -> str:
    rounds = [r for r in records if r.get("kind") == "compaction"]
    if not rounds:
        return (
            '<section id="compactions"><h2>Compactions</h2>'
            "<p>No compaction: the model saw the full history at every call.</p></section>"
        )
    asks = [r for r in records if r.get("kind") == "summarizer_call"]
    parts = []
    for pos, r in enumerate(records):
        if r.get("kind") != "compaction":
            continue
        n = (r.get("event") or {}).get("round")
        mine = [a for a in asks if a.get("call") == r.get("call") and a.get("round", n) == n]
        parts.append(_round(r, mine, _views(records, pos, history) if history else ""))
    note = (
        ""
        if history
        else '<p class="muted">No sim given: message contents are not shown (pass --sim).</p>'
    )
    return (
        f'<section id="compactions"><h2>Compactions ({len(rounds)} rounds)</h2>'
        + (
            LEGEND + f'<p class="muted">Per-message tokens: {_e(tokenizer)}; totals '
            "include the summary block, as the trigger counts.</p>"
            if history
            else note
        )
        + "".join(parts)
        + "</section>"
    )


def _call_of(calls, message_index):
    """The model call whose reply is history message `message_index` (its history_len),
    else the last call that saw fewer messages."""
    best = None
    for c in calls:
        if (c.get("history_len") or 0) <= message_index:
            best = c["call"]
    return best


def _badge(label) -> str:
    return f'<span class="badge {_e(label)}">{_e(label)}</span>'


def _call_link(call) -> str:
    return f'<a href="#call-{_e(call)}">{_e(call)}</a>' if call is not None else _v(None)


def _write_labels(writes, calls) -> tuple[list, list, dict]:
    """(gold rows, unmatched agent rows, {call: [timeline html]}): each agent write's model
    call, and the label it earned (its gold write's label, or extra / error / unanswered)."""
    agent = writes.get("agent_writes") or []
    gold = writes.get("gold_writes") or []
    gold_label = {g["gold_index"]: g["label"] for g in gold}
    by_call = {}
    for a in agent:
        a["_call"] = _call_of(calls, a["message_index"])
        label = (
            gold_label.get(a["gold_index"], a["label"]) if a["label"] == "matched" else a["label"]
        )
        by_call.setdefault(a["_call"], []).append(f"{_e(a['tool'])} {_badge(label)}")
    return gold, [a for a in agent if a["label"] != "matched"], by_call


def _writes(writes, calls) -> str:
    if writes is None:
        return (
            '<section id="writes"><h2>Gold writes</h2><p class="muted">No gold-write '
            "labels: pass the sim (--sim) to match the agent's writes.</p></section>"
        )
    gold, unmatched, _ = _write_labels(writes, calls)
    agent = writes.get("agent_writes") or []
    rows = []
    for g in gold:
        j = g.get("agent_call_index")
        a = agent[j] if j is not None and j < len(agent) else None
        rows.append(
            f'<tr class="gold"><td>{_v(g["gold_index"])}</td><td>{_e(g["tool"])}</td>'
            f"<td>{_e(g.get('primary_key'))} = {_e(g.get('primary_value'))}</td>"
            f"<td>{_badge(g['label'])}</td>"
            f"<td>{_call_link(a['_call']) if a else _v(None)}</td>"
            f"<td>{_v(a['message_index'] if a else None)}</td><td>{_v(g.get('cost'))}</td>"
            f"<td>{_v(g.get('n_wrong_leaves'))} / {_v(g.get('n_leaves'))}</td></tr>"
        )
    for a in unmatched:
        rows.append(
            f'<tr class="agent"><td>&#8212;</td><td>{_e(a["tool"])}</td>'
            f"<td>{_e(a.get('primary_key'))} = {_e(a.get('primary_value'))}</td>"
            f"<td>{_badge(a['label'])}</td><td>{_call_link(a['_call'])}</td>"
            f'<td>{_v(a["message_index"])}</td><td colspan="2">'
            f"<code>{_e(a.get('arguments'))}</code></td></tr>"
        )
    labels = [g["label"] for g in gold]
    n = {k: labels.count(k) for k in ("correct", "wrong-argument", "missing")}
    n["extra"] = sum(a["label"] == "extra" for a in unmatched)
    errors = sum(a["label"] in ("error", "unanswered") for a in unmatched)
    tally = ", ".join(f"{v} {k}" for k, v in n.items()) + (f", {errors} error" if errors else "")
    head = (
        "<tr><th>gold #</th><th>tool</th><th>record</th><th>label</th><th>call</th>"
        "<th>message</th><th>cost</th><th>wrong leaves</th></tr>"
    )
    return (
        f'<section id="writes"><h2>Gold writes ({len(gold)})</h2><p>{tally}</p>'
        f"<table>{head}" + "".join(rows) + "</table></section>"
    )


def _raw(records) -> str:
    body = "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in records)
    return (
        f'<section id="records"><h2>Raw trace</h2><details><summary>{len(records)} '
        f"records</summary><pre>{_e(body)}</pre></details></section>"
    )


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def render_html(records: list[dict], history=None, writes=None, tokenizer=None) -> str:
    """The episode page for `records` (trace.read_trace). `history`: the episode's
    SimulationRun or its bridge dicts (measures.history_dicts); without it the rounds show
    statistics and indices only. Per-message tokens use the configured tokenizer.
    `writes`: matching.episode_rows output (`episode_writes`), for the gold-write labels.
    `tokenizer`: how the per-message counts were made (default: the configured spec)."""
    history = history_dicts(history) if history is not None else None
    meta = _first(records, "meta")
    calls = [r for r in records if r.get("kind") == "model_call"]
    rounds = [r for r in records if r.get("kind") == "compaction"]
    writes = (
        None
        if writes is None
        else {k: [dict(x) for x in writes.get(k) or []] for k in ("gold_writes", "agent_writes")}
    )
    by_call = _write_labels(writes, calls)[2] if writes is not None else {}
    body = [
        _header(records),
        _sparkline(meta, calls, rounds),
        _timeline(calls, rounds, by_call),
        _compactions(records, history, tokenizer or tokens.current()["spec"]),
        _writes(writes, calls),
        _raw(records),
    ]
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<meta name='color-scheme' content='light dark'>"
        f"<title>Trace {_e(meta.get('episode_id'))}</title><style>{CSS}</style></head>"
        "<body>" + "".join(body) + "</body></html>"
    )


def use_tokenizer(spec) -> str:
    """Count with the trace's tokenizer when it is available offline (cl100k, a local
    tokenizer.json, or hf:<repo>@<sha> already in the HF cache: never downloads); otherwise
    cl100k. Returns the label shown on the page."""
    try:
        if spec and spec.startswith("hf:"):
            from huggingface_hub import try_to_load_from_cache

            repo, _, rev = spec[len("hf:") :].partition("@")
            path = try_to_load_from_cache(repo, "tokenizer.json", revision=rev)
            if not isinstance(path, str):
                raise FileNotFoundError(spec)
            tokens.configure(path, family=tokens._infer_family(spec))
        else:
            tokens.configure(spec or tokens.DEFAULT_SPEC)
        return spec or tokens.DEFAULT_SPEC
    except Exception:
        tokens.configure(tokens.DEFAULT_SPEC)
        return f"{tokens.DEFAULT_SPEC} (the trace used {spec}; not available offline)"


def episode_writes(records, sim) -> dict:
    """matching.episode_rows for this episode's sim against its task's effective gold writes."""
    from harness import tau2_adapter as t
    from harness.evaluation.matching import evaluate_task_episode

    meta = _first(records, "meta")
    cfg = meta.get("config") or {}
    task = t.load_task(cfg["domain"], cfg["task_id"])
    return evaluate_task_episode(meta.get("episode_id"), cfg["domain"], task, sim.messages)


def _sibling_sim(trace_path: str):
    for suffix in (".trace.jsonl.gz", ".trace.jsonl.gz.partial"):
        if trace_path.endswith(suffix):
            path = trace_path[: -len(suffix)] + ".sim.json.gz"
            return path if os.path.isfile(path) else None
    return None


def main(argv=None) -> str:
    ap = argparse.ArgumentParser(
        prog="python -m harness.viewer", description=__doc__.split("\n")[0]
    )
    ap.add_argument("trace", help="<id>.trace.jsonl.gz (gzipped or plain JSONL)")
    ap.add_argument("--sim", help="<id>.sim.json.gz (default: the sibling file, if present)")
    ap.add_argument("-o", "--out", help="output HTML (default: <id>.trace.html next to the trace)")
    args = ap.parse_args(argv)
    out = args.out or args.trace.removesuffix(".gz").removesuffix(".jsonl") + ".html"
    records = read_trace(args.trace)
    meta = _first(records, "meta")
    sim_path = args.sim or _sibling_sim(args.trace)
    sim = writes = label = None
    if sim_path:
        from harness.tau2_adapter import load_simulation

        sim = load_simulation(sim_path)
        label = use_tokenizer(meta.get("tokenizer"))
        if (meta.get("config") or {}).get("task_id") is not None:
            writes = episode_writes(records, sim)
    page = render_html(records, sim, writes, label)
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
