"""Annotation tooling (spec §6.12; FP2 §2.5 "Label validation", §2.6, §2.7; ticket fp4-1ey.4).

Leaf sample   150 high-information gold-write leaves of the study tasks, stratified with fixed
              quotas (LEAF_QUOTAS) that oversample paraphrase / derived / user / both; seeded.
              annotators/sheet.csv is blind to every automatic label; key.csv holds them.
              Each item has a self-contained HTML packet (annotators/packets/<item>.html).
Agreement     Cohen's κ (analysis/study/stats.py) between the two annotators and between each
              annotator and the labeler, per category (one-vs-rest) and overall; a category
              whose annotator-labeler κ is < 0.8 (or undefined) is flagged "fully hand-label";
              adjudication.csv lists every disagreement.
Failures      40 failed episodes (success == 0 in eval/episodes.csv), 8 per policy, for the
              error taxonomy (FAILURE_CODES, a proposal: FP2 and the spec name no codes).
Spot-check    20 episodes (10 per domain) for simulator errors (FP2 §2.7).

Guidelines for annotators: analysis/annotate/GUIDELINES.md. No network, no LLM; τ² is imported
lazily (sampling, sheets and κ are pure).
"""
import csv
import html
import json
import os
import random
from collections import Counter
from pathlib import Path

SEED = 20261207                       # as analysis/study/stats.weights

# --------------------------------------------------------------------------- #
# Leaf sample
# --------------------------------------------------------------------------- #
LEAF_LABELS = ("user", "tool", "both", "derived")       # provenance.INSTRUCTION_LABELS
# Strata, mutually exclusive, first match wins; quotas sum to 150. Study population
# (high-information leaves, 129 tasks): paraphrase 16, derived 14, user 14, both 134,
# tool-fetched 25, tool-preload 855. The three small strata are taken whole; both is
# oversampled ~3x and tool-fetched ~5x relative to tool-preload.
LEAF_QUOTAS = {"paraphrase": 16, "derived": 14, "user": 14, "both": 46, "tool-fetched": 10,
               "tool-preload": 50}
LEAF_STRATA = tuple(LEAF_QUOTAS)
YES_NO = ("yes", "no")

LEAF_SHEET_COLUMNS = ["item_id", "domain", "task", "tool", "leaf", "value", "packet",
                      "label", "paraphrase", "gold_defect", "notes"]
LEAF_KEY_COLUMNS = ["item_id", "domain", "task", "gold_index", "tool", "leaf_index", "leaf",
                    "arg", "value", "stratum", "label", "user_exact", "user_fuzzy",
                    "in_tool_gold_reads", "in_tool", "tool_source", "low_info"]


def stratum(row: dict) -> str:
    """The leaf's sampling stratum (LEAF_STRATA order, first match)."""
    if row["user_fuzzy"]:
        return "paraphrase"
    if row["label"] in ("derived", "user", "both"):
        return row["label"]
    return "tool-fetched" if row["tool_source"] == "fetched" else "tool-preload"


def allocate(available: dict, quotas: dict) -> dict:
    """min(quota, available) per stratum; each unit of shortfall goes to the stratum with the
    most unsampled items left (ties: quota order). Never more than is available."""
    take = {k: min(q, available.get(k, 0)) for k, q in quotas.items()}
    short = sum(quotas.values()) - sum(take.values())
    for _ in range(short):
        left = {k: available.get(k, 0) - take[k] for k in quotas}
        best = max(quotas, key=lambda k: left[k])        # max keeps the first of equals
        if left[best] <= 0:
            break
        take[best] += 1
    return take


def _task_key(task) -> tuple:
    s = str(task)
    return (0, int(s), s) if s.isdigit() else (1, 0, s)


def leaf_sort_key(r: dict) -> tuple:
    return (r["domain"], _task_key(r["task"]), r["gold_index"], r["leaf_index"])


def stratified_sample(rows: list, key, quotas: dict, rng: random.Random) -> list:
    """Per stratum (quota order), rng.sample of allocate()'s count from the rows in their
    given order; then the whole sample is shuffled."""
    groups = {k: [r for r in rows if key(r) == k] for k in quotas}
    take = allocate({k: len(v) for k, v in groups.items()}, quotas)
    out = []
    for k in quotas:
        out += rng.sample(groups[k], take[k])
    rng.shuffle(out)
    return out


def sample_leaves(rows: list, quotas: dict = None, seed: int = SEED) -> list[dict]:
    """The blind leaf sample. rows: instruction_labels rows with a `domain` field. Low-
    information leaves are dropped. Returns copies with `stratum` and `item_id` (L001...,
    in shuffled order); deterministic in (rows as a set, quotas, seed)."""
    quotas = LEAF_QUOTAS if quotas is None else quotas
    pool = sorted((dict(r, stratum=stratum(r)) for r in rows if not r["low_info"]),
                  key=leaf_sort_key)
    out = stratified_sample(pool, lambda r: r["stratum"], quotas, random.Random(seed))
    width = max(3, len(str(len(out))))
    for i, r in enumerate(out, start=1):
        r["item_id"] = f"L{i:0{width}d}"
    return out


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True)
    return str(v)


def write_csv(path, columns: list, rows: list) -> None:
    """CSV with exactly `columns` (missing keys → ""), None → "", lists/dicts as JSON, LF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns)
        for r in rows:
            w.writerow([_cell(r.get(c)) for c in columns])


def read_csv(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _value_text(v) -> str:
    return v if isinstance(v, str) else json.dumps(v)


def write_leaf_sheets(sample: list, out) -> None:
    """out/annotators/sheet.csv (blind; label columns empty) and out/key.csv (labeler)."""
    out = Path(out)
    sheet = [{"item_id": r["item_id"], "domain": r["domain"], "task": r["task"],
              "tool": r["tool"], "leaf": r["leaf"], "value": _value_text(r["value"]),
              "packet": f"packets/{r['item_id']}.html"} for r in sample]
    write_csv(out / "annotators" / "sheet.csv", LEAF_SHEET_COLUMNS, sheet)
    key = [dict(r, value=_value_text(r["value"])) for r in sample]
    write_csv(out / "key.csv", LEAF_KEY_COLUMNS, key)


# --------------------------------------------------------------------------- #
# HTML (self-contained: inline CSS, no script, no external asset; every string escaped)
# --------------------------------------------------------------------------- #
CSS = """
:root{--bg:#fff;--fg:#1d1f23;--muted:#62666d;--line:#d9dbe0;--panel:#f6f7f9;--accent:#2a78d6;
--mark:#fff2b3;--ok:#1b7f4c;--warn:#a86a00;--bad:#b3261e}
@media (prefers-color-scheme: dark){:root{--bg:#16181c;--fg:#e6e7ea;--muted:#a0a4ab;
--line:#33363d;--panel:#1f2227;--accent:#6aa7ef;--mark:#4a4115;--ok:#5fd39a;--warn:#f0b54a;
--bad:#ff8a80}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,
sans-serif;margin:0 auto;max-width:1100px;padding:16px}
h1{font-size:20px;margin:0 0 8px}h2{font-size:17px;border-bottom:1px solid var(--line);
padding-bottom:4px;margin-top:28px}h3{font-size:14px;margin:16px 0 4px}
a{color:var(--accent)}code,pre{font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace}
pre{white-space:pre-wrap;word-break:break-word;margin:0;background:var(--panel);
border:1px solid var(--line);border-radius:4px;padding:8px}
table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid var(--line);
padding:3px 6px;text-align:left;vertical-align:top}th{color:var(--muted);font-weight:600}
tr.target{background:var(--mark);font-weight:600}
.big{font-size:18px;font-weight:600;overflow-wrap:anywhere}
.muted{color:var(--muted)}.note{background:var(--panel);border-left:3px solid var(--accent);
padding:6px 10px}
.correct{color:var(--ok)}.wrong-argument,.extra{color:var(--warn)}
.missing,.error,.unanswered{color:var(--bad)}
"""


def esc(x) -> str:
    """HTML-escape any value (quotes included)."""
    return html.escape("" if x is None else str(x), quote=True)


def page(title: str, body: str) -> str:
    return ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>{esc(title)}</title><style>{CSS}</style></head>\n<body>\n{body}\n"
            "</body></html>\n")


def _json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def pretty(text) -> str:
    """A tool output, pretty-printed when it is JSON (values unchanged), else verbatim."""
    try:
        return json.dumps(json.loads(text), indent=2, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(text)


def _call(name: str, args) -> str:
    return f"{esc(name)}(<code>{esc(_json(args or {}))}</code>)"


def _type(v) -> str:
    return ("boolean" if isinstance(v, bool) else "number" if isinstance(v, (int, float))
            else "string" if isinstance(v, str) else type(v).__name__)


# --------------------------------------------------------------------------- #
# Leaf packets
# --------------------------------------------------------------------------- #
INSTRUCTION_FIELDS = (("reason_for_call", "Reason for call"), ("known_info", "Known info"),
                      ("unknown_info", "Unknown info"),
                      ("task_instructions", "Task instructions"))
SECTIONS = {
    "preload": ("Preloaded records",
                "Read for the agent before the conversation starts (the customer's profile and "
                "every reservation / order with its products), in this order."),
    "gold": ("Records read along the gold trajectory",
             "The reads of the reference solution, run in order on the task's database; the "
             "gold writes between them are executed (marked below) and change later reads."),
    "search": ("Flight searches",
               "Airline only: direct and one-stop searches the agent may run for the flights "
               "of the gold writes (every pair of the legs' airports, every leg date)."),
}


def instruction_parts(task) -> list[tuple[str, str]]:
    """(heading, text) of the user-scenario text that provenance.instructions_text joins with
    newlines: reason_for_call, known_info, unknown_info, task_instructions, persona."""
    us = json.loads(task.model_dump_json()).get("user_scenario") or {}
    ins = us.get("instructions")
    if isinstance(ins, str):
        return [("Instructions", ins)]
    if not ins:
        return []
    parts = [(head, str(ins[k])) for k, head in INSTRUCTION_FIELDS if ins.get(k)]
    if us.get("persona"):
        parts.append(("Persona", str(us["persona"])))
    return parts


def reachable_outputs(domain: str, task) -> list[dict]:
    """Every read-tool output the instruction-level labeler searches (provenance.tool_outputs),
    verbatim, in order: {section, tool, arguments, output}. section: gold (the gold trajectory;
    a write has output None: executed, not a record), preload, search (airline flight
    searches). Calls that error are left out, as the labeler ignores them."""
    from tau2.data_model.message import ToolCall

    from harness import tau2_adapter as t
    from harness.episode import _resolve_user_id, preload_calls
    from harness.evaluation import provenance as p

    def read(env, section, name, args):
        try:
            out.append({"section": section, "tool": name, "arguments": args,
                        "output": t.read_tool_output(env, name, args)})
        except ValueError:
            pass

    out = []
    writes = t.WRITE_TOOLS[domain]
    env = t.fresh_environment(domain)
    for a in task.evaluation_criteria.actions or []:
        if a.name in writes:
            env.get_response(ToolCall(id="w", name=a.name, arguments=a.arguments,
                                      requestor="assistant"))
            out.append({"section": "gold", "tool": a.name, "arguments": a.arguments,
                        "output": None})
        elif a.name not in p.NOT_READS:
            read(env, "gold", a.name, a.arguments)
    env = t.fresh_environment(domain)
    user_id = _resolve_user_id(task, env)
    for name, args in preload_calls(domain, user_id, env):
        read(env, "preload", name, args)
    if domain == "airline":
        for name, args in p._search_calls(task, env.tools.db):
            read(env, "search", name, args)
    order = {s: i for i, s in enumerate(SECTIONS)}
    return sorted(out, key=lambda o: order[o["section"]])       # stable within a section


def _records_html(outputs: list) -> str:
    parts = []
    for section, (title, blurb) in SECTIONS.items():
        rows = [o for o in outputs if o["section"] == section]
        if not rows:
            continue
        parts.append(f'<h2 id="{section}">{esc(title)}</h2><p class="muted">{esc(blurb)}</p>')
        for n, o in enumerate(rows, start=1):
            if o["output"] is None:
                parts.append(f"<h3>{n}. write executed: {_call(o['tool'], o['arguments'])}</h3>")
            else:
                parts.append(f"<h3>{n}. {_call(o['tool'], o['arguments'])}</h3>"
                             f"<pre>{esc(pretty(o['output']))}</pre>")
    return "\n".join(parts)


def _instructions_html(parts: list) -> str:
    if not parts:
        return '<p class="muted">(no user-scenario instructions)</p>'
    return "\n".join(f"<h3>{esc(h)}</h3><pre>{esc(text)}</pre>" for h, text in parts)


def leaf_packet(item: dict, instructions: list, write: dict, outputs: list) -> str:
    """HTML context packet for one sampled leaf: the value, the gold write (its leaves, the
    labelled one marked), the customer's instructions and every reachable read output.
    Uses only item's identity fields (item_id, domain, task, tool, leaf_index, leaf, value):
    never an automatic label."""
    from harness.evaluation.matching import compare_args

    leaves = compare_args(write["arguments"], None)[0]
    k = item["leaf_index"]
    if leaves[k].path != item["leaf"]:
        raise ValueError(f"{item['item_id']}: leaf {k} is {leaves[k].path}, not {item['leaf']}")
    mark = {k: ' class="target"'}
    rows = "".join(
        f"<tr{mark.get(i, '')}><td>{i}</td><td><code>{esc(lf.path)}"
        f"</code></td><td><code>{esc(_json(lf.gold))}</code></td></tr>"
        for i, lf in enumerate(leaves))
    v = item["value"]
    body = f"""<h1>Leaf {esc(item['item_id'])}</h1>
<p class="muted">{esc(item['domain'])} task {esc(item['task'])}. Label this one value in
<code>sheet.csv</code> (row {esc(item['item_id'])}): <b>label</b> = user / tool / both / derived,
<b>paraphrase</b> = yes / no. See GUIDELINES.md. Use your browser's find (Ctrl/Cmd-F) to search
the instructions and records.</p>
<section id="value"><h2>The value</h2>
<p class="big"><code>{esc(_value_text(v))}</code></p>
<p>type: {esc(_type(v))}; argument <code>{esc(item['leaf'])}</code> of
<code>{esc(item['tool'])}</code></p></section>
<section id="write"><h2>The gold write</h2>
<p>{_call(write['name'], write['arguments'])}</p>
<table><tr><th>#</th><th>leaf</th><th>gold value</th></tr>{rows}</table></section>
<section id="instructions"><h2>Customer instructions</h2>
<p class="note">What the simulated customer is told. τ²'s simulated "today" is 2024-05-15, so
"tomorrow" is 2024-05-16.</p>
{_instructions_html(instructions)}</section>
<section id="records">{_records_html(outputs)}</section>"""
    return page(f"Leaf {item['item_id']}", body)


GUIDELINES = Path(__file__).with_name("GUIDELINES.md")


def study_leaf_rows(domains=("airline", "retail")) -> tuple[list, dict]:
    """instruction_labels rows (+ domain) over every study task's effective gold writes (the
    call run_eval makes), and {(domain, task_id): (task, gold)}."""
    from harness import episode
    from harness.evaluation import provenance as p

    rows, tasks = [], {}
    for d in domains:
        for task in episode.study_tasks(d):
            gold = episode.effective_gold_writes(d, task)
            tasks[(d, str(task.id))] = (task, gold)
            rows += [dict(r, domain=d) for r in p.instruction_labels(d, task, gold)]
    return rows, tasks


def _write_text(path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path, obj) -> None:
    _write_text(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def build_leaf_sample(out, seed: int = SEED, quotas: dict = None,
                      domains=("airline", "retail")) -> dict:
    """Write the leaf sample to `out`: annotators/{sheet.csv, packets/*.html, GUIDELINES.md}
    (send this folder), key.csv (keep: automatic labels) and manifest.json. Returns the
    manifest."""
    quotas = LEAF_QUOTAS if quotas is None else quotas
    out = Path(out)
    rows, tasks = study_leaf_rows(domains)
    sample = sample_leaves(rows, quotas, seed)
    write_leaf_sheets(sample, out)
    cache = {}
    for item in sample:
        k = (item["domain"], item["task"])
        task, gold = tasks[k]
        if k not in cache:
            cache[k] = (instruction_parts(task), reachable_outputs(item["domain"], task))
        parts, outputs = cache[k]
        _write_text(out / "annotators" / "packets" / f"{item['item_id']}.html",
                    leaf_packet(item, parts, gold[item["gold_index"]], outputs))
    if GUIDELINES.exists():
        _write_text(out / "annotators" / "GUIDELINES.md", GUIDELINES.read_text(encoding="utf-8"))
    high = [r for r in rows if not r["low_info"]]
    available = Counter(stratum(r) for r in high)
    drawn = Counter(r["stratum"] for r in sample)
    manifest = {"kind": "leaves", "seed": seed, "domains": list(domains),
                "n_tasks": len(tasks), "n_leaves": len(rows), "n_high_info": len(high),
                "quotas": dict(quotas), "available": {s: available.get(s, 0) for s in quotas},
                "drawn": {s: drawn.get(s, 0) for s in quotas}, "n_items": len(sample)}
    _write_json(out / "manifest.json", manifest)
    return manifest
