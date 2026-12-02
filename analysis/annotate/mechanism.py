"""Hand-coded mechanism taxonomy of missing gold writes (ticket fp4-35k.35; EXPLORATORY,
PREREG §12: not a pre-registered analysis).

Why does a required write go missing under compaction? Two people code a fixed, seeded sample
of missing-write episodes with one primary mechanism per missing gold write (codebook:
analysis/annotate/CODEBOOK-mechanism.md, shipped as CODEBOOK.md), and this module samples,
builds blind HTML packets, and computes agreement and mechanism shares.

Sample      From results/<run>/eval/*.csv of the given runs (default: the seed-1 and seed-2
            core runs), episodes with >= 1 missing gold write, minus every episode that
            analysis/study/exclusions.json drops (A2 blocks included). Main stratum: L1-L4,
            30 airline + 30 retail, quotas 7/8 per domain x policy so that each policy has 15
            (CELL_QUOTAS); contrast stratum: 10 L0 (5 + 5). rng = random.Random(SEED) over the
            pool sorted by episode_id; a short cell passes its shortfall to the cell of the same
            domain with the most episodes left (annotate.allocate). The 70 episodes are shuffled
            and named E01..E70; each missing gold write is one coding item "E07-1" (packet E07,
            gold_index 1).
Blinding    The coder sees domain, task and the trajectory, never the episode id, policy, r,
            seed, budget, token counts, or the compaction rule. Compacted messages are marked
            "hidden from call N" whatever the policy did to them (drop, mask, summarize), but the
            content still betrays the family: a summary block means L3/L4, hidden tool results
            next to visible customer turns suggest L2, an episode with no compaction is L0 or a
            short L1-L4 run. key.csv (kept outside the repo) maps items to conditions.
Agreement   Cohen's κ on the primary code (overall K x K, and one-vs-rest per code),
            adjudication sheet for disagreements, and mechanism shares by domain x policy:
            per cell (raw), and pooled over L1-L4 weighted by each episode's inverse sampling
            fraction (cell population / cell sample).

No network, no LLM. τ² is imported lazily (packets need the task instructions and the sims).
"""

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from analysis.annotate import annotate as an
from analysis.annotate.annotate import esc
from harness.runlog import sha256_file as sha256

SEED = an.SEED  # 20261207
DEFAULT_RUNS = (
    "results/2026-11-25-core-qwen3.5-9b-seed1-dtai",
    "results/2026-11-25-core-qwen3.5-9b-seed2",
)
DOMAINS = ("airline", "retail")
MAIN_POLICIES = ("L1", "L2", "L3", "L4")
CONTRAST = "L0"
N_PER_DOMAIN = 30
N_CONTRAST = 10

# Codes in precedence order (CODEBOOK-mechanism.md "Decision procedure"): the first code
# whose definition fits is the primary code. (name, one-line definition)
CODES = {
    "not-requested": "the customer never asked for this change, and not because the agent was "
    "stuck on something else",
    "wrong-record": "the agent made a successful write meant for this request, but on another "
    "record (or with another write tool), and never the gold write",
    "write-failed": "the agent called the gold write on the right record, every attempt "
    "returned an error, and it never succeeded",
    "lost-request": "at the break point the customer's request was no longer in the agent's "
    "view (hidden, only the stub, or a summary without it), and the agent lost "
    "track of it",
    "relookup-loop": "the request was still known, but the agent kept repeating reads, "
    "searches or questions (2+ repeats) and never reached the write",
    "declared-done": "the agent said it had done (or was doing) the change, or wrapped up, "
    "without calling the write",
    "refused": "the agent declined, said it could not do it, or transferred to a human",
    "stop-at-confirm": "the customer's last turn gave the go-ahead and ended the conversation "
    "in the same turn, so the agent never got a turn to write",
    "user-ended": "the customer ended the conversation while the agent was still on track, "
    "not in a go-ahead turn",
    "other": "none of the above (describe in notes)",
}
CODE_LIST = tuple(CODES)
_NUMBERED = {str(i): c for i, c in enumerate(CODE_LIST, start=1)}

SHEET_COLUMNS = [
    "item_id",
    "packet",
    "domain",
    "task",
    "gold_index",
    "tool",
    "record",
    "primary_code",
    "secondary_code",
    "notes",
]
KEY_COLUMNS = [
    "item_id",
    "packet_id",
    "stratum",
    "run",
    "episode_id",
    "domain",
    "task",
    "seed",
    "policy",
    "r",
    "gold_index",
    "tool",
    "primary_key",
    "primary_value",
    "termination",
    "n_missing",
    "cell_population",
    "cell_sample",
    "weight",
]
KAPPA_COLUMNS = ["pair", "subset", "category", "n", "n_rater_1", "n_rater_2", "agree", "kappa"]
SHARE_COLUMNS = ["source", "domain", "policy", "code", "n_items", "n_total", "share", "weighted"]
CODEBOOK = Path(__file__).with_name("CODEBOOK-mechanism.md")
README = Path(__file__).with_name("README-mechanism.md")


# --------------------------------------------------------------------------- #
# Sample
# --------------------------------------------------------------------------- #
def cell_quotas(n_per_domain: int = N_PER_DOMAIN, domains=DOMAINS, policies=MAIN_POLICIES) -> dict:
    """{(domain, policy): quota}: n_per_domain per domain, split evenly over policies; the
    remainder rotates over policies from domain to domain so each policy's total is as even as
    possible (30 per domain over 4 policies: airline L1 L2 = 8, L3 L4 = 7; retail the reverse)."""
    p = len(policies)
    base, rem = divmod(n_per_domain, p)
    return {
        (d, pol): base + (((j - i * rem) % p) < rem)
        for i, d in enumerate(domains)
        for j, pol in enumerate(policies)
    }


def contrast_quotas(n: int = N_CONTRAST, domains=DOMAINS) -> dict:
    return {(d, CONTRAST): q for d, q in an.even_quotas(domains, n).items()}


def _cell(r: dict) -> tuple:
    return (r["domain"], r["policy"])


def population(runs, excl=None) -> list[dict]:
    """Episode rows (eval/episodes.csv of every run, with `run`) that have >= 1 missing gold
    write and are not dropped by the exclusions (A2 blocks included), sorted by episode_id."""
    from analysis.study import exclusions

    excl = exclusions.load() if excl is None else excl
    out = []
    for run in runs:
        for r in an.read_csv(Path(run) / "eval" / "episodes.csv"):
            if int(r["n_missing"]) < 1 or excl.drops_episode(r["domain"], r["task"], r["seed"]):
                continue
            out.append(dict(r, run=str(run)))
    ids = [r["episode_id"] for r in out]
    if len(set(ids)) != len(ids):
        raise ValueError("episode ids repeat across runs")
    return sorted(out, key=lambda r: r["episode_id"])


def _allocate_by_domain(available: dict, quotas: dict) -> dict:
    """annotate.allocate within each domain: a short cell's shortfall goes to the cell of the
    same domain with the most episodes left, never across domains."""
    take = {}
    for d in sorted({k[0] for k in quotas}):
        q = {k: v for k, v in quotas.items() if k[0] == d}
        take.update(an.allocate({k: available.get(k, 0) for k in q}, q))
    return take


def draw(pool: list, seed: int = SEED, main: dict = None, contrast: dict = None) -> tuple:
    """(episodes, cells): the seeded stratified draw. episodes carry `stratum` (main /
    contrast), `packet_id` (E01..., in shuffled order), `cell_population`, `cell_sample`,
    `weight`. cells: {(domain, policy): {"quota", "available", "drawn"}}."""
    main = cell_quotas() if main is None else main
    contrast = contrast_quotas() if contrast is None else contrast
    rng = random.Random(seed)
    pool = sorted(pool, key=lambda r: r["episode_id"])
    groups = defaultdict(list)
    for r in pool:
        groups[_cell(r)].append(r)
    out, cells = [], {}
    for stratum, quotas in (("main", main), ("contrast", contrast)):
        take = _allocate_by_domain({k: len(groups[k]) for k in quotas}, quotas)
        for k in quotas:
            picked = rng.sample(groups[k], take[k])
            cells[k] = {"quota": quotas[k], "available": len(groups[k]), "drawn": take[k]}
            for r in picked:
                out.append(
                    dict(
                        r,
                        stratum=stratum,
                        cell_population=len(groups[k]),
                        cell_sample=take[k],
                        weight=len(groups[k]) / take[k],
                    )
                )
    rng.shuffle(out)
    width = max(2, len(str(len(out))))
    for i, r in enumerate(out, start=1):
        r["packet_id"] = f"E{i:0{width}d}"
    return out, cells


def missing_writes(episodes: list, gold_rows: dict) -> list[dict]:
    """One coding item per missing gold write of each sampled episode, in packet order."""
    items = []
    for e in sorted(episodes, key=lambda r: r["packet_id"]):
        miss = [g for g in gold_rows.get(e["episode_id"], []) if g["label"] == "missing"]
        if len(miss) != int(e["n_missing"]):
            raise ValueError(
                f"{e['episode_id']}: {len(miss)} missing gold writes in "
                f"gold_writes.csv, episodes.csv says {e['n_missing']}"
            )
        for g in sorted(miss, key=lambda g: int(g["gold_index"])):
            items.append(
                {
                    **e,
                    "item_id": f"{e['packet_id']}-{g['gold_index']}",
                    "gold_index": g["gold_index"],
                    "tool": g["tool"],
                    "primary_key": g["primary_key"],
                    "primary_value": g["primary_value"],
                    "record": f"{g['primary_key']} = {g['primary_value']}",
                    "packet": f"packets/{e['packet_id']}.html",
                }
            )
    return items


# --------------------------------------------------------------------------- #
# Packets (self-contained HTML: inline CSS, no script, every string escaped)
# --------------------------------------------------------------------------- #
CSS = (
    an.CSS
    + """
tr.user td{background:var(--panel)}tr.hidden-msg td.who,tr.hidden-msg td.txt{opacity:.62}
tr.write td{border-left:3px solid var(--warn)}tr.round td{background:var(--mark)}
mark{background:var(--mark);color:inherit;padding:0 1px}
.flag{color:var(--bad);font-weight:600}.box{border:2px solid var(--bad);border-radius:6px;
padding:8px 12px;margin:8px 0}td.idx,td.call{white-space:nowrap;color:var(--muted)}
summary{cursor:pointer}
"""
)
END = {
    "user_stop": "the customer ended the conversation (###STOP###, out-of-scope or "
    "transfer message)",
    "max_steps": "the step cap was reached (the episode was cut off)",
    "too_many_errors": "too many tool errors in a row (the episode was cut off)",
    "agent_stop": "the agent ended the conversation",
    "agent_empty": "the agent returned an empty reply (the episode was cut off)",
}
STUB_TEXT = "[Earlier messages in this conversation are not shown.]"


def _args(raw):
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return raw
    return raw or {}


def _calls_of(m: dict) -> list:
    out = []
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function") or tc
        out.append((fn.get("name"), _args(fn.get("arguments")), tc.get("id")))
    return out


def hidden_from(records: list) -> dict:
    """{history index: the model call from which the message was no longer shown verbatim}
    (dropped, masked or summarized: one label for all, to keep the policy blind)."""
    out = {}
    for r in records:
        if r.get("kind") != "compaction":
            continue
        snap = r.get("snapshot") or {}
        shown = set(snap.get("view_idx") or [])
        masked = {int(k) for k in (snap.get("masked") or {})}
        for i in range(snap.get("history_len") or 0):
            if i not in out and (i not in shown or i in masked):
                out[i] = r["call"]
    return out


def _mark_values(text_html: str, values: list) -> str:
    """Wrap every occurrence of an (escaped) value in <mark>; longest first, one pass."""
    vals = sorted({esc(v) for v in values if v}, key=len, reverse=True)
    if not vals:
        return text_html
    pat = re.compile("|".join(re.escape(v) for v in vals))
    return pat.sub(lambda m: f"<mark>{m.group(0)}</mark>", text_html)


def _ranges(xs) -> str:
    xs = sorted(xs)
    out, i = [], 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
            j += 1
        out.append(f"#{xs[i]}" if i == j else f"#{xs[i]}-{xs[j]}")
        i = j + 1
    return ", ".join(out)


def _value(leaf: dict) -> str:
    """A leaf's gold value as text: JSON strings unquoted, anything else as JSON."""
    v = _args(leaf["gold_value"])
    return v if isinstance(v, str) else json.dumps(v)


def _highlight_values(gold: list, leaves: list) -> list:
    """Strings to highlight: each missing write's record id and its high-information gold
    leaf values (>= 3 characters)."""
    miss = {g["gold_index"] for g in gold if g["label"] == "missing"}
    vals = [g["primary_value"] for g in gold if g["label"] == "missing"]
    for lf in leaves:
        if lf["gold_index"] in miss and str(lf.get("low_info")) != "True":
            v = _value(lf)
            if len(v) >= 3:
                vals.append(v)
    return vals


def _gold_html(pid: str, gold: list, leaves: list) -> str:
    parts = []
    for g in sorted(gold, key=lambda g: int(g["gold_index"])):
        if g["label"] != "missing":
            continue
        rows = "".join(
            f"<tr><td><code>{esc(lf['leaf'])}</code></td><td><code>{esc(_value(lf))}</code>"
            "</td></tr>"
            for lf in leaves
            if lf["gold_index"] == g["gold_index"]
        )
        parts.append(
            f'<div class="box" id="item-{esc(pid)}-{esc(g["gold_index"])}"><h3>Item '
            f"<code>{esc(pid)}-{esc(g['gold_index'])}</code>: missing <code>{esc(g['tool'])}"
            f"</code> on {esc(g['primary_key'])} = <mark>{esc(g['primary_value'])}</mark></h3>"
            f"<table><tr><th>argument</th><th>gold value</th></tr>{rows}</table></div>"
        )
    others = [g for g in gold if g["label"] != "missing"]
    other = ""
    if others:
        other = (
            "<p>Other gold writes of this task (not to code): "
            + "; ".join(
                f"<code>{esc(g['tool'])}</code> on {esc(g['primary_value'])}: {esc(g['label'])}"
                for g in sorted(others, key=lambda g: int(g["gold_index"]))
            )
            + ".</p>"
        )
    return "".join(parts) + other


def _result(w: dict) -> str:
    return (
        "error"
        if w.get("error") == "True"
        else "no result"
        if w.get("label") == "unanswered"
        else "ok"
    )


def _agent_writes_html(writes: list) -> str:
    if not writes:
        return '<p class="muted">The agent made no write call.</p>'
    rows = "".join(
        f"<tr><td>#{esc(w['message_index'])}</td><td><code>{esc(w['tool'])}</code></td>"
        f"<td>{esc(w['primary_key'])} = {esc(w['primary_value'])}</td>"
        f"<td><code>{esc(w['arguments'])}</code></td>"
        f"<td>{_result(w)}</td></tr>"
        for w in writes
    )
    return (
        "<table><tr><th>message</th><th>tool</th><th>record</th><th>arguments</th>"
        f"<th>result</th></tr>{rows}</table>"
    )


def _round_row(rec: dict, newly: list) -> str:
    summ = (rec.get("snapshot") or {}).get("summary")
    s = ""
    if summ:
        s = (
            "<details><summary>The agent sees this summary from here on (click)</summary>"
            f"<pre>{esc(summ)}</pre></details>"
        )
    what = (
        f"{len(newly)} earlier message(s) no longer shown verbatim: {_ranges(newly)}"
        if newly
        else "no further message hidden"
    )
    return (
        f'<tr class="round"><td class="idx"></td><td class="call">call {esc(rec["call"])}'
        f'</td><td class="who">compaction</td><td class="txt"><b>Compaction before call '
        f"{esc(rec['call'])}</b>: {what}.{s}</td><td></td></tr>"
    )


def transcript(
    records: list, history: list, values: list, write_msgs: set, preload_msgs: int = 0
) -> str:
    """The whole trajectory: one row per history message (index, model call, who, text, from
    which call it was hidden), compaction rounds inline, repeated reads flagged."""
    calls = {r["history_len"]: r for r in records if r.get("kind") == "model_call"}
    rounds = {r["call"]: r for r in records if r.get("kind") == "compaction"}
    hidden = hidden_from(records)
    seen_round = set()
    first_read, results = {}, {}
    for m in history:
        if m.get("role") == "tool":
            results[m.get("tool_call_id")] = str(m.get("content") or "")
    rows = []
    for i, m in enumerate(history):
        c = calls.get(i)
        if c is not None:
            if c["call"] in rounds and c["call"] not in seen_round:
                seen_round.add(c["call"])
                newly = sorted(k for k, v in hidden.items() if v == c["call"])
                rows.append(_round_row(rounds[c["call"]], newly))
        role = m.get("role") or "?"
        content = m.get("content")
        text = "" if content is None else content if isinstance(content, str) else an._json(content)
        if role == "system":
            continue
        pre = i < preload_msgs
        who = (
            "record"
            if role == "tool"
            else "customer"
            if role == "user"
            else role
            if role != "assistant"
            else "preloaded read"
            if pre and m.get("tool_calls")
            else "agent"
            if c is not None or m.get("tool_calls")
            else "agent (fixed greeting)"
        )
        call_cell = ""
        if c is not None:
            call_cell = f"call {c['call']}"
            if c.get("stub"):
                call_cell += (
                    '<br><span class="flag" title="the view held no customer turn">stub view</span>'
                )
            if c.get("finish_reason") == "length":
                call_cell += '<br><span class="flag">reply cut at length cap</span>'
        if role == "tool":
            out = an.pretty(text)
            head = text[:160] + ("…" if len(text) > 160 else "")
            body = (
                f"<details><summary><code>{esc(m.get('name'))}</code> → "
                f"{_mark_values(esc(head), values)}</summary>"
                f"<pre>{_mark_values(esc(out), values)}</pre></details>"
            )
        else:
            body = f"<pre>{_mark_values(esc(text), values)}</pre>" if text else ""
            for name, args, cid in _calls_of(m):
                key = (name, json.dumps(args, sort_keys=True))
                note = ""
                if key in first_read:
                    note = f' <span class="flag">repeat of the call in #{first_read[key]}</span>'
                elif not str(results.get(cid, "Error")).startswith("Error"):
                    first_read[key] = i
                tag = "WRITE " if i in write_msgs else ""
                body += (
                    f"<div>→ <b>{tag}</b><code>{esc(name)}("
                    f"{_mark_values(esc(an._json(args)), values)})</code>{note}</div>"
                )
        if text.strip().startswith(STUB_TEXT):
            who = "stub"
        h = hidden.get(i)
        cls = " ".join(
            x for x in (role, "hidden-msg" if h else "", "write" if i in write_msgs else "") if x
        )
        rows.append(
            f'<tr class="{esc(cls)}"><td class="idx">#{i}</td><td class="call">'
            f'{call_cell}</td><td class="who">{esc(who)}</td><td class="txt">{body}'
            f"</td><td>{'hidden from call ' + str(h) if h else ''}</td></tr>"
        )
    return (
        "<table><tr><th>msg</th><th>model call</th><th>who</th><th>message</th>"
        "<th>shown to the agent?</th></tr>" + "".join(rows) + "</table>"
    )


def packet(
    ep: dict,
    records: list,
    history: list,
    gold: list,
    leaves: list,
    writes: list,
    instructions: list,
) -> str:
    """HTML packet for one sampled episode. ep needs packet_id, domain, task, termination;
    gold / leaves / writes are this episode's rows of gold_writes / leaves / agent_writes.csv.
    Never shows the episode id, policy, r, seed, budget or token counts."""
    pid = ep["packet_id"]
    meta = next((r for r in records if r.get("kind") == "meta"), {})
    pre = int(meta.get("preload_msgs") or 0)
    values = _highlight_values(gold, leaves)
    write_msgs = {int(w["message_index"]) for w in writes}
    n_rounds = sum(1 for r in records if r.get("kind") == "compaction")
    n_calls = sum(1 for r in records if r.get("kind") == "model_call")
    term = ep.get("termination") or ""
    items = [f"{pid}-{g['gold_index']}" for g in gold if g["label"] == "missing"]
    body = f"""<h1>Episode {esc(pid)}</h1>
<p class="muted">{esc(ep["domain"])} task {esc(ep["task"])}. Code each item below in your
sheet (rows {esc(", ".join(items))}): <b>primary_code</b>, optional <b>secondary_code</b>,
<b>notes</b>. See CODEBOOK.md. Use your browser's find (Ctrl/Cmd-F); highlighted text is the
missing write's record id and gold values.</p>
<section id="missing"><h2>Missing gold write(s)</h2>{_gold_html(pid, gold, leaves)}</section>
<section id="ending"><h2>How the episode ended</h2>
<p><b>{esc(END.get(term, term))}</b> after {n_calls} agent model calls; {n_rounds}
compaction round(s) (rows marked "compaction" below).</p></section>
<section id="instructions"><h2>What the simulated customer was told</h2>
<details open><summary>Customer instructions</summary>
<p class="note">τ²'s simulated "today" is 2024-05-15.</p>
{an._instructions_html(instructions)}</details></section>
<section id="agent-writes"><h2>Every write call the agent made</h2>
{_agent_writes_html(writes)}</section>
<section id="transcript"><h2>Transcript</h2>
<p class="note">One row per message. "model call N" marks the agent reply produced by the N-th
model call. "Hidden from call N": from that call on the agent no longer saw this message
verbatim (it was removed, replaced by a placeholder, or folded into a summary). Rows marked
"compaction" say what was hidden before that call and, if there is one, show the summary the
agent saw instead. "stub view": the agent's view held no customer turn at that call, so the
line "{esc(STUB_TEXT)}" stood in for the conversation. Records preloaded before the greeting
are at the top. Tool outputs are folded: click to open.</p>
{transcript(records, history, values, write_msgs, pre)}</section>"""
    return an.page(f"Episode {pid}", body).replace(
        f"<style>{an.CSS}</style>", f"<style>{CSS}</style>"
    )


# --------------------------------------------------------------------------- #
# Building the package
# --------------------------------------------------------------------------- #
def _by_episode(rows: list) -> dict:
    out = defaultdict(list)
    for r in rows:
        out[r["episode_id"]].append(r)
    return out


def _read_run(run) -> tuple[dict, dict, dict]:
    ev = Path(run) / "eval"
    return (
        _by_episode(an.read_csv(ev / "gold_writes.csv")),
        _by_episode(an.read_csv(ev / "leaves.csv")),
        _by_episode(an.read_csv(ev / "agent_writes.csv")),
    )


def _episode_inputs(run, episode_id: str) -> tuple[list, list]:
    from harness import tau2_adapter as t
    from harness.evaluation.measures import history_dicts
    from harness.trace import read_trace

    d = Path(run) / "episodes"
    records = read_trace(str(d / f"{episode_id}.trace.jsonl.gz"))
    return records, history_dicts(t.load_simulation(str(d / f"{episode_id}.sim.json.gz")))


def build(out, runs=DEFAULT_RUNS, seed: int = SEED, excl=None) -> dict:
    """out/annotators/{sheet.csv, packets/E*.html, CODEBOOK.md, README.md} (send this folder),
    out/key.csv (keep outside the repo: conditions), out/manifest.json, out/SHA256SUMS."""
    out = Path(out)
    pool = population(runs, excl)
    episodes, cells = draw(pool, seed)
    run_rows = {str(run): _read_run(run) for run in runs}
    gold_all = {}
    for g, _, _ in run_rows.values():
        gold_all.update(g)
    items = missing_writes(episodes, gold_all)
    ann = out / "annotators"
    for e in sorted(episodes, key=lambda r: r["packet_id"]):
        gold, leaves, writes = (x.get(e["episode_id"], []) for x in run_rows[e["run"]])
        records, history = _episode_inputs(e["run"], e["episode_id"])
        an._write_text(
            ann / "packets" / f"{e['packet_id']}.html",
            packet(
                e,
                records,
                history,
                gold,
                leaves,
                writes,
                an._instructions_for(e["domain"], e["task"]),
            ),
        )
    an.write_csv(ann / "sheet.csv", SHEET_COLUMNS, items)
    an.write_csv(
        out / "key.csv",
        KEY_COLUMNS,
        [dict(i, run=Path(i["run"]).name, weight=round(i["weight"], 6)) for i in items],
    )
    for src, name in ((CODEBOOK, "CODEBOOK.md"), (README, "README.md")):
        if src.exists():
            an._write_text(ann / name, src.read_text(encoding="utf-8"))
    by_stratum = Counter(e["stratum"] for e in episodes)
    manifest = {
        "kind": "mechanism",
        "exploratory": "PREREG §12; ticket fp4-35k.35",
        "seed": seed,
        "runs": [Path(r).name for r in runs],
        "population": "episodes with >= 1 missing gold write, exclusions.json applied "
        "(A2 blocks dropped)",
        "n_population": len(pool),
        "cells": {f"{d} {p}": v for (d, p), v in sorted(cells.items())},
        "n_episodes": len(episodes),
        "n_episodes_by_stratum": dict(sorted(by_stratum.items())),
        "n_items": len(items),
        "n_items_by_stratum": dict(sorted(Counter(i["stratum"] for i in items).items())),
        "n_distinct_tasks": {
            d: len({e["task"] for e in episodes if e["domain"] == d}) for d in DOMAINS
        },
    }
    an._write_json(out / "manifest.json", manifest)
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text(
        "".join(f"{sha256(p)}  {p.relative_to(out).as_posix()}\n" for p in files), encoding="utf-8"
    )
    return manifest


# --------------------------------------------------------------------------- #
# Filled sheets: validation, κ, adjudication, shares
# --------------------------------------------------------------------------- #
def norm_code(v) -> str:
    """'Lost request', 'lost_request', ' 4 ' → 'lost-request'; '' stays ''."""
    s = re.sub(r"[\s_]+", "-", (v or "").strip().lower()).strip("-")
    s = s.split("(")[0].rstrip("-:.,") if s else s
    return _NUMBERED.get(s, s)


def read_sheet(path) -> dict:
    """{item_id: row} with primary_code / secondary_code normalized. Raises ValueError naming
    every row with a missing or unknown primary code, an unknown secondary code, a secondary
    equal to the primary, or 'other' without notes."""
    rows = an.read_csv(path)
    if not rows or "primary_code" not in rows[0]:
        raise ValueError(f"{path}: not a mechanism sheet (no primary_code column)")
    out, bad = {}, []
    for r in rows:
        r = dict(r)
        p, s = norm_code(r.get("primary_code")), norm_code(r.get("secondary_code"))
        if p not in CODES:
            bad.append(f"{r['item_id']} primary_code={r.get('primary_code')!r}")
        if s and s not in CODES:
            bad.append(f"{r['item_id']} secondary_code={r.get('secondary_code')!r}")
        if s and s == p:
            bad.append(f"{r['item_id']} secondary_code equals primary_code")
        if "other" in (p, s) and not (r.get("notes") or "").strip():
            bad.append(f"{r['item_id']} 'other' needs a description in notes")
        r["primary_code"], r["secondary_code"] = p, s
        if r["item_id"] in out:
            bad.append(f"{r['item_id']} appears twice")
        out[r["item_id"]] = r
    if bad:
        raise ValueError(f"{path}: invalid rows (codes: {', '.join(CODE_LIST)}): " + "; ".join(bad))
    return out


def read_key(path) -> dict:
    return {r["item_id"]: r for r in an.read_csv(path)}


def _kappa_rows(pair: str, subset: str, a: list, b: list) -> list[dict]:
    rows = []
    cats = [(an.ALL, CODE_LIST, a, b)] + [
        (
            c,
            ("yes", "no"),
            ["yes" if v == c else "no" for v in a],
            ["yes" if v == c else "no" for v in b],
        )
        for c in CODE_LIST
    ]
    for cat, labels, x, y in cats:
        if cat != an.ALL and c_absent(x, y):
            continue
        k = an._kappa(x, y, labels) if x else float("nan")
        rows.append(
            {
                "pair": pair,
                "subset": subset,
                "category": cat,
                "n": len(x),
                "n_rater_1": None if cat == an.ALL else x.count("yes"),
                "n_rater_2": None if cat == an.ALL else y.count("yes"),
                "agree": round(sum(u == v for u, v in zip(x, y)) / len(x), 4) if x else None,
                "kappa": an._json_float(k),
            }
        )
    return rows


def c_absent(x: list, y: list) -> bool:
    """Neither rater used the category: its one-vs-rest κ is undefined, so no row."""
    return "yes" not in x and "yes" not in y


def agreement(sheets: dict, key: dict) -> list[dict]:
    """κ rows for the two raters: every item, the main (L1-L4) items, the contrast (L0)
    items; overall K x K and one-vs-rest per code used by either rater."""
    (n1, s1), (n2, s2) = sheets.items()
    out = []
    for subset, keep in (
        ("all", lambda i: True),
        ("L1-L4", lambda i: key[i]["stratum"] == "main"),
        ("L0", lambda i: key[i]["stratum"] == "contrast"),
    ):
        ids = sorted(i for i in s1 if keep(i))
        out += _kappa_rows(
            f"{n1}-{n2}",
            subset,
            [s1[i]["primary_code"] for i in ids],
            [s2[i]["primary_code"] for i in ids],
        )
    return out


def load(paths: list, key_path, names: list = None) -> tuple[dict, dict]:
    if len(paths) != 2:
        raise ValueError("give exactly two filled sheets")
    names = names or [an.rater_name(p).removeprefix("mechanism_") for p in paths]
    if len(set(names)) != 2:
        raise ValueError(f"rater names must differ: {names} (use --names)")
    sheets = {n: read_sheet(p) for n, p in zip(names, paths)}
    key = read_key(key_path)
    for n, s in sheets.items():
        if set(s) != set(key):
            miss, extra = sorted(set(key) - set(s)), sorted(set(s) - set(key))
            raise ValueError(f"{n}: items differ from the key (missing {miss}, extra {extra})")
    return sheets, key


def adjudication(sheets: dict, key: dict) -> tuple[list, list]:
    """(columns, rows): one row per item whose primary codes differ."""
    (n1, s1), (n2, s2) = sheets.items()
    cols = ["item_id", "packet", "domain", "task", "gold_index", "tool", "record"]
    rated = [f"{n}_{c}" for n in (n1, n2) for c in ("primary_code", "secondary_code", "notes")]
    rows = []
    for i in sorted(s1):
        if s1[i]["primary_code"] == s2[i]["primary_code"]:
            continue
        row = {c: s1[i].get(c, "") for c in cols}
        for n, s in sheets.items():
            for c in ("primary_code", "secondary_code", "notes"):
                row[f"{n}_{c}"] = s[i].get(c, "")
        rows.append(row)
    return cols + rated + ["adjudicated_primary_code", "adjudicator", "rationale"], rows


def final_codes(sheets: dict, adjudicated=None) -> dict:
    """{item_id: primary code}: the agreed code, or the adjudicated one (adjudication.csv with
    adjudicated_primary_code filled). Raises ValueError for a disagreement left open."""
    (_, s1), (_, s2) = sheets.items()
    adj = {}
    if adjudicated is not None:
        for r in an.read_csv(adjudicated):
            c = norm_code(r.get("adjudicated_primary_code"))
            if c and c not in CODES:
                raise ValueError(
                    f"{adjudicated}: {r['item_id']} adjudicated_primary_code="
                    f"{r.get('adjudicated_primary_code')!r}"
                )
            if c:
                adj[r["item_id"]] = c
    out, open_ = {}, []
    for i in sorted(s1):
        a, b = s1[i]["primary_code"], s2[i]["primary_code"]
        if a == b:
            out[i] = a
        elif i in adj:
            out[i] = adj[i]
        else:
            open_.append(i)
    if open_:
        raise ValueError("disagreements without adjudicated_primary_code: " + ", ".join(open_))
    return out


def shares(codes: dict, key: dict, source: str) -> list[dict]:
    """Mechanism shares among the coded missing writes: per domain x policy cell (raw), and
    per domain and over both domains pooled over L1-L4 (weighted by the episode's inverse
    sampling fraction; L0 stays separate)."""
    rows = []

    def add(domain, policy, ids, weighted):
        w = {i: float(key[i]["weight"]) if weighted else 1.0 for i in ids}
        tot = sum(w.values())
        for c in CODE_LIST:
            hit = [i for i in ids if codes[i] == c]
            rows.append(
                {
                    "source": source,
                    "domain": domain,
                    "policy": policy,
                    "code": c,
                    "n_items": len(hit),
                    "n_total": len(ids),
                    "share": round(sum(w[i] for i in hit) / tot, 4) if tot else None,
                    "weighted": weighted,
                }
            )

    for d in DOMAINS:
        for p in MAIN_POLICIES + (CONTRAST,):
            ids = [i for i in codes if key[i]["domain"] == d and key[i]["policy"] == p]
            if ids:
                add(d, p, ids, False)
        ids = [i for i in codes if key[i]["domain"] == d and key[i]["stratum"] == "main"]
        add(d, "L1-L4", ids, True)
    add("both", "L1-L4", [i for i in codes if key[i]["stratum"] == "main"], True)
    ids = [i for i in codes if key[i]["stratum"] == "contrast"]
    if ids:
        add("both", CONTRAST, ids, True)
    return rows


def run(paths: list, key_path, out, names: list = None, adjudicated=None) -> dict:
    """Write out/kappa.csv, out/adjudication.csv, out/shares.csv (each rater's codes, and the
    final codes when every disagreement is adjudicated) and out/summary.json. Returns the
    summary plus `share_rows` (the shares.csv rows)."""
    sheets, key = load(paths, key_path, names)
    out = Path(out)
    k = agreement(sheets, key)
    an.write_csv(out / "kappa.csv", KAPPA_COLUMNS, k)
    cols, adj = adjudication(sheets, key)
    an.write_csv(out / "adjudication.csv", cols, adj)
    share_rows = []
    for n, s in sheets.items():
        share_rows += shares({i: r["primary_code"] for i, r in s.items()}, key, n)
    final = None
    if adjudicated is not None or not adj:
        final = final_codes(sheets, adjudicated)
        share_rows += shares(final, key, "final")
    an.write_csv(out / "shares.csv", SHARE_COLUMNS, share_rows)
    overall = next(r for r in k if r["subset"] == "all" and r["category"] == an.ALL)
    summary = {
        "label": "EXPLORATORY (PREREG §12): hand-coded mechanism of missing writes",
        "raters": list(sheets),
        "n_items": len(key),
        "kappa_primary": overall["kappa"],
        "agree_primary": overall["agree"],
        "n_disagreements": len(adj),
        "final": final is not None,
        "files": ["kappa.csv", "adjudication.csv", "shares.csv"],
    }
    an._write_json(out / "summary.json", summary)
    return dict(summary, share_rows=share_rows)


def shares_table(rows: list, source: str = "final") -> str:
    """A plain-text table of shares (rows: domain policy; columns: codes) for one source."""
    rows = [r for r in rows if r["source"] == source]
    cells = []
    for r in rows:
        if (r["domain"], r["policy"]) not in cells:
            cells.append((r["domain"], r["policy"]))
    used = [c for c in CODE_LIST if any(r["code"] == c and r["n_items"] for r in rows)]
    lines = ["cell".ljust(16) + "n".rjust(4) + "".join(c[:14].rjust(16) for c in used)]
    for d, p in cells:
        rs = {r["code"]: r for r in rows if (r["domain"], r["policy"]) == (d, p)}
        n = next(iter(rs.values()))["n_total"]
        lines.append(
            f"{d} {p}".ljust(16)
            + str(n).rjust(4)
            + "".join(
                ("" if rs[c]["share"] is None else f"{100 * rs[c]['share']:.0f}%").rjust(16)
                for c in used
            )
        )
    return "\n".join(lines)


def write_key_dir(key_csv, key_dir) -> str:
    """Copy key.csv into key_dir (created mode 700, file mode 600); return its SHA-256."""
    import os

    key_dir = Path(key_dir)
    key_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(key_dir, 0o700)
    dst = key_dir / "key.csv"
    dst.write_bytes(Path(key_csv).read_bytes())
    os.chmod(dst, 0o600)
    return sha256(dst)
