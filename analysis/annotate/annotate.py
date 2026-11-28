"""Annotation tooling (spec §6.12; FP2 §2.5 "Label validation", §2.6, §2.7; ticket fp4-1ey.4).

Leaf sample   150 high-information gold-write leaves of the study tasks, stratified with fixed
              quotas (LEAF_QUOTAS) that oversample paraphrase / derived / user / both; seeded.
              annotators/sheet.csv is blind to every automatic label; key.csv holds them.
              Each item has a self-contained HTML packet (annotators/packets/<item>.html).
Agreement     Cohen's κ (analysis/study/stats.py) between the two annotators and between each
              annotator and the labeler, per category (one-vs-rest) and overall, each with a 95%
              percentile bootstrap CI over the items (2,000 replicates, seed 20261207;
              replicates with undefined κ counted); a category whose annotator-labeler κ is
              < 0.8 (or undefined) is flagged for DEVIATIONS D59's caveat and sensitivity (not
              full hand-labelling); adjudication.csv lists every disagreement. With the filled
              adjudication sheet (leaves): human_labels.csv (adjudicated label of every item,
              joined to the key) and the labeler's error rate per category re-weighted to the
              high-information population by the sampling fractions (manifest.json).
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

import numpy as np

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


# --------------------------------------------------------------------------- #
# Codes for the failure taxonomy and the simulator spot-check
# --------------------------------------------------------------------------- #
# PROPOSAL: FP2 and the spec ask for "11 starter codes" but name none. One primary code per
# failed episode (the first error that made it fail), an optional secondary code, and a
# separate context_loss flag for the mechanism the study is about.
FAILURE_CODES = {
    "F01": ("request-dropped", "a requested change was never attempted: the agent forgot, "
                               "ignored or misunderstood part of the request (a missing write)"),
    "F02": ("wrong-record", "the right action on the wrong record: another order, reservation "
                            "or user of the same customer"),
    "F03": ("wrong-record-value", "an argument copied wrongly from a record the agent saw or "
                                  "could fetch (item variant, payment method, flight number)"),
    "F04": ("wrong-dialogue-value", "an argument the customer stated is wrong (address, date, "
                                    "name, choice between options)"),
    "F05": ("wrong-derived-value", "a computed argument is wrong (amount, count, total)"),
    "F06": ("invented-value", "an argument found nowhere in the dialogue or any record "
                              "(a hallucinated ID or value)"),
    "F07": ("unrequested-write", "a write the customer did not ask for, or one the policy "
                                 "forbids, or a write made without the required confirmation"),
    "F08": ("write-error-unrecovered", "a write call returned an error and the agent gave up "
                                       "or retried wrongly"),
    "F09": ("premature-end", "the episode ended before the work was done: step cap, empty "
                             "reply, context overflow, transfer to a human, early goodbye"),
    "F10": ("simulator-error", "the simulated customer broke its instructions (wrong info, "
                               "stopped early, changed the request) so the gold was unreachable"),
    "F11": ("gold-or-task-defect", "the gold write cannot be produced by an agent following the "
                                   "instructions and policy (candidate exclusion, PREREG §11.3)"),
}
CONTEXT_LOSS = ("yes", "no", "unclear")
SIM_ERROR_TYPES = {
    "S1": ("wrong-info", "states a fact that contradicts the instructions (wrong ID, date, "
                         "address, item)"),
    "S2": ("invented-request", "asks for something the instructions do not ask for"),
    "S3": ("dropped-request", "never asks for part of what the instructions ask for"),
    "S4": ("premature-stop", "ends the conversation (###STOP###) before its task is done"),
    "S5": ("no-stop", "keeps talking after the task is done or loops"),
    "S6": ("role-confusion", "acts as the agent, or answers its own questions"),
    "S7": ("other", "any other departure from the instructions (say what in notes)"),
}
AFFECTS = ("yes", "no", "unclear")


# --------------------------------------------------------------------------- #
# Label sheets, Cohen's κ, adjudication
# --------------------------------------------------------------------------- #
TARGET_KAPPA = 0.8              # Artstein & Poesio (2008); FP2 §2.5
LABELER = "labeler"
ALL = "(all)"
# Per kind: scored columns (κ) with allowed values, blank defaults, optional validated
# columns, free columns, and the context copied to the adjudication sheet.
KINDS = {
    "leaves": {"scored": {"label": LEAF_LABELS, "paraphrase": YES_NO},
               "blank": {"paraphrase": "no"}, "optional": {"gold_defect": YES_NO},
               "free": ["gold_defect", "notes"],
               "context": ["domain", "task", "tool", "leaf", "value", "packet"]},
    "failures": {"scored": {"code": tuple(FAILURE_CODES), "context_loss": CONTEXT_LOSS},
                 "blank": {}, "optional": {"secondary_code": tuple(FAILURE_CODES),
                                           "gold_defect": YES_NO},
                 "free": ["secondary_code", "gold_defect", "notes"],
                 "context": ["episode_id", "domain", "task", "policy", "r", "packet", "viewer"]},
    "spotcheck": {"scored": {"sim_error": YES_NO}, "blank": {},
                  "optional": {"sim_error_type": tuple(SIM_ERROR_TYPES),
                               "affects_outcome": AFFECTS},
                  "free": ["sim_error_type", "affects_outcome", "notes"],
                  "context": ["episode_id", "domain", "task", "policy", "r", "packet",
                              "viewer"]},
}
KIND_BY_COLUMN = {"label": "leaves", "code": "failures", "sim_error": "spotcheck"}
KAPPA_COLUMNS = ["pair", "rater_1", "rater_2", "column", "category", "n", "n_rater_1",
                 "n_rater_2", "agree", "kappa", "ci_lo", "ci_hi", "n_boot", "n_boot_undefined",
                 "below_target"]
# D59: 95% percentile bootstrap CI of every κ over the items (resampled with replacement, the
# same replicates for every pair and category); replicates with undefined κ are dropped from the
# percentiles and counted.
N_BOOT_KAPPA = 2000
BOOT_SEED = SEED
CI_LEVEL = 0.95
D59_ACTION = ("D59: report κ with its 95% CI, caveat every result that uses the category, "
              "sensitivity with the adjudicated labels (no full hand-labelling)")
MANIFEST = Path(__file__).parent / "labels" / "leaves" / "manifest.json"
_ALIASES = {"y": "yes", "n": "no", "true": "yes", "false": "no"}


def _norm(value: str, allowed: tuple) -> str:
    v = (value or "").strip()
    if not v:
        return ""
    if allowed and allowed[0][:1].isupper():          # code ids: F01, S3
        v = v.split()[0].rstrip(":,.").upper()
    else:
        v = v.lower()
        v = _ALIASES.get(v, v) if allowed in (YES_NO, CONTEXT_LOSS, AFFECTS) else v
    return v


def sheet_kind(columns) -> str:
    for col, kind in KIND_BY_COLUMN.items():
        if col in columns:
            return kind
    raise ValueError(f"not a label sheet: none of {sorted(KIND_BY_COLUMN)} in {list(columns)}")


def rater_name(path) -> str:
    """File stem without its kind prefix: leaves_kk.csv → kk."""
    stem = Path(path).stem
    for kind in KINDS:
        if stem.startswith(kind + "_"):
            return stem[len(kind) + 1:]
    return stem


def read_sheet(path, kind: str = None) -> tuple[str, dict]:
    """(kind, {item_id: row}) of a filled label sheet, scored and optional columns normalized;
    raises ValueError naming every item with a missing or invalid value."""
    rows = read_csv(path)
    if not rows:
        raise ValueError(f"{path}: no rows")
    kind = kind or sheet_kind(rows[0])
    spec = KINDS[kind]
    out, bad = {}, []
    for r in rows:
        r = dict(r)
        for col, allowed in spec["scored"].items():
            v = _norm(r.get(col), allowed) or spec["blank"].get(col, "")
            if v not in allowed:
                bad.append(f"{r['item_id']} {col}={r.get(col)!r}")
            r[col] = v
        for col, allowed in spec["optional"].items():
            v = _norm(r.get(col), allowed)
            if v and v not in allowed:
                bad.append(f"{r['item_id']} {col}={r.get(col)!r}")
            r[col] = v
        out[r["item_id"]] = r
    if bad:
        raise ValueError(f"{path}: missing or invalid values (allowed: "
                         f"{ {c: list(a) for c, a in spec['scored'].items()} }): "
                         + "; ".join(bad))
    return kind, out


def read_key(path) -> dict:
    """Labeler rows of a leaf key.csv as rater rows: label, paraphrase (user_fuzzy)."""
    return {r["item_id"]: {"item_id": r["item_id"], "label": r["label"],
                           "paraphrase": "yes" if r["user_fuzzy"] in ("True", "true", "1")
                           else "no"}
            for r in read_csv(path)}


def load_raters(paths: list, key=None, names: list = None) -> dict:
    """{"_kind": kind, rater: {item_id: row}, ..., "labeler": ...} for two or more filled
    sheets of the same kind and items (and the leaf key, if given)."""
    names = names or [rater_name(p) for p in paths]
    if len(set(names)) != len(names):
        raise ValueError(f"rater names must differ: {names} (use --names)")
    kinds, raters = set(), {}
    for name, path in zip(names, paths):
        kind, rows = read_sheet(path)
        kinds.add(kind)
        raters[name] = rows
    if len(kinds) != 1:
        raise ValueError(f"sheets of different kinds: {sorted(kinds)}")
    if key is not None:
        if kinds != {"leaves"}:
            raise ValueError("--key is the leaf sample's key.csv; other kinds have no labeler")
        raters[LABELER] = read_key(key)
    items = set().union(*(set(r) for r in raters.values()))
    missing = [f"{n}: {', '.join(sorted(items - set(r)))}" for n, r in raters.items()
               if items - set(r)]
    if missing:
        raise ValueError("items missing from a sheet: " + "; ".join(missing))
    return {"_kind": kinds.pop(), **raters}


def confusion_counts(a: list, b: list, labels) -> list:
    from analysis.study.stats import confusion_matrix

    return confusion_matrix(a, b, labels).tolist()


def _kappa(a: list, b: list, labels) -> float:
    from analysis.study.stats import cohen_kappa

    return cohen_kappa(confusion_counts(a, b, labels))


def _raters(raters: dict) -> list:
    return [n for n in raters if not n.startswith("_")]


def pairs(names: list) -> list[tuple[str, str]]:
    """Annotator pairs first, then each annotator against the labeler."""
    ann = [n for n in names if n != LABELER]
    out = [(x, y) for i, x in enumerate(ann) for y in ann[i + 1:]]
    return out + ([(x, LABELER) for x in ann] if LABELER in names else [])


def _below(k: float) -> bool:
    return k != k or k < TARGET_KAPPA - 1e-9          # NaN counts as below (conservative)


def bootstrap_indices(n: int, n_boot: int = N_BOOT_KAPPA, seed: int = BOOT_SEED) -> np.ndarray:
    """[n_boot, n] item indices drawn with replacement (numpy default_rng(seed))."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def kappa_replicates(a: list, b: list, labels, idx: np.ndarray) -> np.ndarray:
    """Cohen's κ (as stats.cohen_kappa) on each bootstrap replicate idx[k] of the paired labels
    a, b; NaN where it is undefined (p_e = 1)."""
    pos = {lab: i for i, lab in enumerate(labels)}
    ia, ib = np.array([pos[x] for x in a]), np.array([pos[y] for y in b])
    ra, rb = ia[idx], ib[idx]
    n = idx.shape[1]
    po = (ra == rb).mean(axis=1)
    pe = sum((ra == k).sum(axis=1) * (rb == k).sum(axis=1) for k in range(len(labels))) / n**2
    undefined = np.isclose(pe, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (po - pe) / (1 - pe)
    k[undefined] = np.nan
    return k


def kappa_ci(ks: np.ndarray, level: float = CI_LEVEL) -> tuple[float, float, int]:
    """(lo, hi, n undefined): percentile CI over the defined replicates (NaN if none)."""
    ok = ks[~np.isnan(ks)]
    if not len(ok):
        return float("nan"), float("nan"), len(ks)
    tail = (1 - level) / 2 * 100
    return (float(np.percentile(ok, tail)), float(np.percentile(ok, 100 - tail)),
            int(len(ks) - len(ok)))


def agreement(raters: dict, kind: str = None, n_boot: int = N_BOOT_KAPPA,
              seed: int = BOOT_SEED) -> list[dict]:
    """κ rows (KAPPA_COLUMNS) for every pair and scored column: the overall K×K κ (category
    "(all)") and, for columns with more than two values, one-vs-rest κ per category; each with
    its percentile bootstrap CI (n_boot replicates of the items, shared by every row; n_boot 0:
    no CI)."""
    kind = kind or raters["_kind"]
    names = _raters(raters)
    items = sorted(raters[names[0]])
    idx = bootstrap_indices(len(items), n_boot, seed) if n_boot else None
    rows = []
    for x, y in pairs(names):
        for col, allowed in KINDS[kind]["scored"].items():
            a = [raters[x][i][col] for i in items]
            b = [raters[y][i][col] for i in items]
            cats = [(ALL, allowed, a, b)]
            if len(allowed) > 2:
                cats += [(c, ("yes", "no"), ["yes" if v == c else "no" for v in a],
                          ["yes" if v == c else "no" for v in b]) for c in allowed]
            for cat, labels, a2, b2 in cats:
                k = _kappa(a2, b2, labels)
                lo, hi, und = (kappa_ci(kappa_replicates(a2, b2, labels, idx)) if n_boot
                               else (float("nan"), float("nan"), 0))
                rows.append({"pair": f"{x}-{y}", "rater_1": x, "rater_2": y, "column": col,
                             "category": cat, "n": len(items),
                             "n_rater_1": None if cat == ALL else a2.count("yes"),
                             "n_rater_2": None if cat == ALL else b2.count("yes"),
                             "agree": sum(u == v for u, v in zip(a2, b2)) / len(items),
                             "kappa": k, "ci_lo": lo, "ci_hi": hi, "n_boot": n_boot,
                             "n_boot_undefined": und, "below_target": _below(k)})
    return rows


def _binary_columns() -> set:
    return {c for spec in KINDS.values() for c, a in spec["scored"].items() if len(a) <= 2}


def _flag_rows(rows: list, labeler_pairs: bool) -> list[dict]:
    binary = _binary_columns()
    keep = [r for r in rows if r["pair"].endswith("-" + LABELER) == labeler_pairs
            and (r["category"] != ALL or r["column"] in binary)]
    order = []
    for r in keep:
        if (r["column"], r["category"]) not in order:
            order.append((r["column"], r["category"]))
    out = []
    for col, cat in order:
        rs = [r for r in keep if (r["column"], r["category"]) == (col, cat)]
        if any(_below(r["kappa"]) for r in rs):
            out.append({"column": col, "category": cat,
                        "kappas": {r["pair"]: _json_float(r["kappa"]) for r in rs},
                        "ci": {r["pair"]: [_json_float(r.get("ci_lo")),
                                           _json_float(r.get("ci_hi"))] for r in rs},
                        "n_boot_undefined": {r["pair"]: r.get("n_boot_undefined")
                                             for r in rs}})
    return out


def d59_flags(rows: list) -> list[dict]:
    """Categories (per column) where any annotator-labeler κ (point estimate) is < 0.8 or
    undefined. PREREG §1 / FP2 §2.5 said "fully hand-label"; DEVIATIONS D59 replaced that, before
    any κ existed, with κ + CI, a caveat on every result that uses the category and a
    sensitivity with the adjudicated labels. Binary columns count as one category."""
    return [dict(f, action=D59_ACTION) for f in _flag_rows(rows, True)]


def low_agreement(rows: list) -> list[dict]:
    """Categories where an annotator pair's κ is < 0.8 or undefined (reported)."""
    return _flag_rows(rows, False)


def _json_float(x):
    return None if x is None or x != x else round(float(x), 4)


def adjudication(raters: dict, kind: str = None) -> list[dict]:
    """One row per item where any two raters differ on a scored column, or any annotator
    flagged a gold defect: context, every rater's values and notes, which pairs disagree,
    and empty adjudicated_* / adjudicator / rationale columns."""
    kind = kind or raters["_kind"]
    spec = KINDS[kind]
    names = _raters(raters)
    ann = [n for n in names if n != LABELER]
    out = []
    for item in sorted(raters[names[0]]):
        why = []
        for col in spec["scored"]:
            diff = [f"{x}-{y}" for x, y in pairs(names)
                    if raters[x][item][col] != raters[y][item][col]]
            if diff:
                why.append(f"{col}: {', '.join(diff)}")
        if any(raters[n][item].get("gold_defect") == "yes" for n in ann):
            why.append("gold_defect flagged")
        if not why:
            continue
        first = raters[ann[0]][item]
        row = {"item_id": item, **{c: first.get(c, "") for c in spec["context"]}}
        for col in spec["scored"]:
            for n in names:
                row[f"{n}_{col}"] = raters[n][item][col]
        for col in spec["free"]:
            for n in ann:
                row[f"{n}_{col}"] = raters[n][item].get(col, "")
        row["disagreement"] = "; ".join(why)
        row.update({f"adjudicated_{c}": "" for c in spec["scored"]})
        row.update({"adjudicator": "", "rationale": ""})
        out.append(row)
    return out


def adjudication_columns(raters: dict, kind: str = None) -> list:
    kind = kind or raters["_kind"]
    spec = KINDS[kind]
    names = _raters(raters)
    ann = [n for n in names if n != LABELER]
    return (["item_id", *spec["context"]]
            + [f"{n}_{c}" for c in spec["scored"] for n in names]
            + [f"{n}_{c}" for c in spec["free"] for n in ann]
            + ["disagreement", *[f"adjudicated_{c}" for c in spec["scored"]],
               "adjudicator", "rationale"])


def final_labels(raters: dict, adjudicated, kind: str = None) -> dict:
    """{item_id: {scored column: final human value}}: the adjudicated_<column> of the filled
    adjudication sheet (a path or its rows) where given, else the annotators' common value.
    Raises ValueError naming every item whose annotators disagree with no adjudicated value, or
    whose adjudicated value is not allowed."""
    kind = kind or raters["_kind"]
    spec = KINDS[kind]
    ann = [n for n in _raters(raters) if n != LABELER]
    rows = read_csv(adjudicated) if isinstance(adjudicated, (str, os.PathLike)) else adjudicated
    adj = {r["item_id"]: r for r in rows or []}
    unknown = sorted(set(adj) - set(raters[ann[0]]))
    if unknown:
        raise ValueError(f"adjudication rows for items not in the sheets: {', '.join(unknown)}")
    out, bad = {}, []
    for item in sorted(raters[ann[0]]):
        out[item] = {}
        for col, allowed in spec["scored"].items():
            given = adj.get(item, {}).get(f"adjudicated_{col}", "")
            v = _norm(given, allowed)
            if v:
                if v not in allowed:
                    bad.append(f"{item} adjudicated_{col}={given!r} (allowed: {list(allowed)})")
                out[item][col] = v
                continue
            vals = {raters[n][item][col] for n in ann}
            if len(vals) != 1:
                bad.append(f"{item} {col}: annotators disagree, adjudicated_{col} empty")
            out[item][col] = vals.pop() if len(vals) == 1 else ""
    if bad:
        raise ValueError("adjudication incomplete: " + "; ".join(bad))
    return out


HUMAN_LABEL_COLUMNS = ["item_id", "domain", "task", "gold_index", "tool", "leaf_index", "leaf",
                       "value", "stratum", "labeler_label", "labeler_paraphrase", "human_label",
                       "human_paraphrase"]


def human_label_rows(final: dict, key_rows: list) -> list[dict]:
    """HUMAN_LABEL_COLUMNS rows: the key's join columns (domain, task, effective gold-write index,
    leaf index) and stratum, the labeler's label and paraphrase, the adjudicated human ones."""
    labeler = {r["item_id"]: r for r in key_rows}
    missing = sorted(set(final) ^ set(labeler))
    if missing:
        raise ValueError(f"items in only one of the sheets and the key: {', '.join(missing)}")
    out = []
    for item in sorted(final):
        k = labeler[item]
        out.append({"item_id": item, **{c: k[c] for c in ("domain", "task", "gold_index", "tool",
                                                          "leaf_index", "leaf", "value",
                                                          "stratum")},
                    "labeler_label": k["label"],
                    "labeler_paraphrase": "yes" if str(k["user_fuzzy"]).lower() in
                    ("true", "1") else "no",
                    "human_label": final[item]["label"],
                    "human_paraphrase": final[item]["paraphrase"]})
    return out


ERROR_RATE_COLUMNS = ["category", "n_sample", "n_sample_labeler", "n_sample_human",
                      "n_disagree_sample", "error_rate", "est_leaves_wrong", "false_rate",
                      "missed_rate", "population"]


def labeler_error_rates(rows: list, manifest: dict) -> list[dict]:
    """The labeler's error rate per category (D59 item 2) from the adjudicated human labels,
    re-weighted to the high-information population by the sampling fractions: an item of
    stratum s weighs available[s] / drawn[s] (manifest.json). Per category c (one-vs-rest;
    "(all)": the label differs; paraphrase: the paraphrase flag differs):
      error_rate        weighted share of the population whose c-membership the labeler gets
                        wrong (est_leaves_wrong: the same as a count of leaves);
      false_rate        of the leaves the labeler puts in c, the weighted share humans do not;
      missed_rate       of the leaves humans put in c, the weighted share the labeler does not
                        (NaN when no sampled leaf is in c by that rater)."""
    avail, drawn = manifest["available"], manifest["drawn"]
    w = []
    for r in rows:
        s = r["stratum"]
        if not drawn.get(s):
            raise ValueError(f"{r['item_id']}: stratum {s!r} not drawn in the manifest")
        w.append(avail[s] / drawn[s])
    w = np.array(w, dtype=float)
    pop = float(w.sum())

    def member(c):
        if c == "paraphrase":
            return (np.array([r["labeler_paraphrase"] == "yes" for r in rows]),
                    np.array([r["human_paraphrase"] == "yes" for r in rows]))
        return (np.array([r["labeler_label"] == c for r in rows]),
                np.array([r["human_label"] == c for r in rows]))

    def share(num, den):
        d = float(w[den].sum())
        return float(w[num & den].sum()) / d if d > 0 else float("nan")

    out = []
    for c in (ALL, *LEAF_LABELS, "paraphrase"):
        if c == ALL:
            lab = hum = None
            wrong = np.array([r["labeler_label"] != r["human_label"] for r in rows])
        else:
            lab, hum = member(c)
            wrong = lab != hum
        out.append({"category": c, "n_sample": len(rows),
                    "n_sample_labeler": None if lab is None else int(lab.sum()),
                    "n_sample_human": None if hum is None else int(hum.sum()),
                    "n_disagree_sample": int(wrong.sum()),
                    "error_rate": float(w[wrong].sum()) / pop,
                    "est_leaves_wrong": float(w[wrong].sum()),
                    "false_rate": float("nan") if lab is None else share(~hum, lab),
                    "missed_rate": float("nan") if hum is None else share(~lab, hum),
                    "population": pop})
    return out


def run_agreement(paths: list, out, key=None, names: list = None, adjudicated=None,
                  manifest=None, n_boot: int = N_BOOT_KAPPA, seed: int = BOOT_SEED) -> dict:
    """Write out/kappa.csv, out/adjudication.csv and out/summary.json; return the summary.
    adjudicated (leaves, needs key): the filled adjudication sheet. It is then an input, not
    rewritten; out/human_labels.csv (HUMAN_LABEL_COLUMNS) and out/error_rates.csv
    (labeler_error_rates, sampling fractions from manifest, default MANIFEST) are written and
    summarized."""
    if adjudicated is not None and key is None:
        raise ValueError("--adjudicated needs --key (leaves: the labeler's key.csv)")
    raters = load_raters(paths, key, names)
    kind = raters["_kind"]
    rows = agreement(raters, n_boot=n_boot, seed=seed)
    adj = adjudication(raters)
    out = Path(out)
    write_csv(out / "kappa.csv", KAPPA_COLUMNS,
              [dict(r, kappa=_json_float(r["kappa"]), agree=round(r["agree"], 4),
                    ci_lo=_json_float(r["ci_lo"]), ci_hi=_json_float(r["ci_hi"]))
               for r in rows])
    if adjudicated is None:
        write_csv(out / "adjudication.csv", adjudication_columns(raters), adj)
    summary = {"kind": kind, "raters": _raters(raters), "n_items": len(raters[_raters(raters)[0]]),
               "target": TARGET_KAPPA, "ci": {"level": CI_LEVEL, "method": "percentile",
                                              "n_boot": n_boot, "seed": seed},
               "flags": d59_flags(rows),
               "low_agreement_between_annotators": low_agreement(rows),
               "n_adjudication": len(adj)}
    if adjudicated is not None:
        final = final_labels(raters, adjudicated)
        human = human_label_rows(final, read_csv(key))
        write_csv(out / "human_labels.csv", HUMAN_LABEL_COLUMNS, human)
        mpath = Path(manifest) if manifest is not None else MANIFEST
        rates = labeler_error_rates(human, json.loads(mpath.read_text(encoding="utf-8")))
        write_csv(out / "error_rates.csv", ERROR_RATE_COLUMNS,
                  [{k: _json_float(v) if isinstance(v, float) else v for k, v in r.items()}
                   for r in rates])
        summary.update(human_labels="human_labels.csv", manifest=str(mpath),
                       error_rates={r["category"]: {k: _json_float(v) if isinstance(v, float)
                                                    else v for k, v in r.items()
                                                    if k != "category"} for r in rates})
    _write_json(out / "summary.json", summary)
    return summary


# --------------------------------------------------------------------------- #
# Episode samples from a run: failures (FP2 §2.6) and the simulator spot-check (FP2 §2.7)
# --------------------------------------------------------------------------- #
POLICIES = ("L0", "L1", "L2", "L3", "L4")
DOMAINS = ("airline", "retail")
N_FAILURES = 40
N_SPOTCHECK = 20
FAILURE_SHEET_COLUMNS = ["item_id", "episode_id", "domain", "task", "policy", "r", "seed",
                         "packet", "viewer", "code", "secondary_code", "context_loss",
                         "gold_defect", "notes"]
SPOTCHECK_SHEET_COLUMNS = ["item_id", "episode_id", "domain", "task", "policy", "r", "seed",
                           "packet", "viewer", "sim_error", "sim_error_type", "affects_outcome",
                           "notes"]
EPISODE_FACTS = ("termination", "success", "db_reward", "communicate_reward", "n_model_calls",
                 "rounds", "n_gold_writes", "n_correct", "n_wrong_argument", "n_missing",
                 "n_extra_writes", "n_error_writes", "n_relookups", "n_reasks")


def even_quotas(keys, n: int) -> dict:
    """n split evenly over keys; the first n % len(keys) keys get one more."""
    keys = list(keys)
    return {k: n // len(keys) + (i < n % len(keys)) for i, k in enumerate(keys)}


def sample_episodes(rows: list, key: str, keys, n: int, seed: int, prefix: str) -> list:
    """Seeded stratified sample of episode rows (even quotas over `keys` of column `key`,
    shortfall moved by allocate); item ids <prefix>01... in shuffled order."""
    pool = sorted((dict(r) for r in rows if r[key] in keys), key=lambda r: r["episode_id"])
    out = stratified_sample(pool, lambda r: r[key], even_quotas(keys, n), random.Random(seed))
    width = max(2, len(str(len(out))))
    for i, r in enumerate(out, start=1):
        r["item_id"] = f"{prefix}{i:0{width}d}"
    return out


def sample_failures(episodes: list, n: int = N_FAILURES, seed: int = SEED) -> list:
    """n failed episodes (success == 0), evenly over policies L0-L4."""
    failed = [r for r in episodes if str(r["success"]) == "0"]
    return sample_episodes(failed, "policy", POLICIES, n, seed, "E")


def sample_spotcheck(episodes: list, n: int = N_SPOTCHECK, seed: int = SEED) -> list:
    """n episodes, half per domain, whatever their outcome."""
    return sample_episodes(episodes, "domain", DOMAINS, n, seed, "P")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _tool_calls_html(m: dict) -> str:
    calls = []
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function") or tc
        args = fn.get("arguments")
        args = args if isinstance(args, str) else _json(args)
        calls.append(f"<div>→ <code>{esc(fn.get('name'))}({esc(args)})</code></div>")
    return "".join(calls)


def transcript_html(history: list) -> str:
    """The episode's messages as a table (#, role, text); tool outputs folded in <details>."""
    rows = []
    for i, m in enumerate(history):
        role = m.get("role") or "?"
        content = m.get("content")
        text = "" if content is None else content if isinstance(content, str) else _json(content)
        if role == "tool":
            body = (f"<details><summary><code>{esc(m.get('name'))}</code> output "
                    f"({len(text)} chars)</summary><pre>{esc(pretty(text))}</pre></details>")
        else:
            body = (f"<pre>{esc(text)}</pre>" if text else "") + _tool_calls_html(m)
        rows.append(f'<tr class="{esc(role)}"><td>{i}</td><td>{esc(role)}</td><td>{body}</td></tr>')
    return ("<table><tr><th>#</th><th>role</th><th>message</th></tr>" + "".join(rows)
            + "</table>")


def _kv_table(pairs) -> str:
    return "<table>" + "".join(f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>"
                               for k, v in pairs) + "</table>"


def _episode_files(run, episode_id: str) -> tuple[Path, Path]:
    d = Path(run) / "episodes"
    return d / f"{episode_id}.trace.jsonl.gz", d / f"{episode_id}.sim.json.gz"


def _history(run, episode_id: str) -> list:
    from harness import tau2_adapter as t
    from harness.evaluation.measures import history_dicts

    return history_dicts(t.load_simulation(str(_episode_files(run, episode_id)[1])))


def _viewer_page(run, episode_id: str, out_html: Path) -> None:
    import contextlib
    import io

    from harness import tokens, viewer

    trace, sim = _episode_files(run, episode_id)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        viewer.main([str(trace), "--sim", str(sim), "-o", str(out_html)])
    tokens.reset()


def _instructions_for(domain: str, task_id: str) -> list:
    from harness import tau2_adapter as t

    return instruction_parts(t.load_task(domain, task_id))


def _viewer_link(item: dict) -> str:
    if not item.get("viewer"):
        return ('<p class="muted">No viewer page was generated; run <code>python -m '
                f"harness.viewer results/&lt;run&gt;/episodes/{esc(item['episode_id'])}"
                ".trace.jsonl.gz</code>.</p>")
    return (f'<p><a href="../{esc(item["viewer"])}">Open the trace viewer</a> (context before and '
            "after every compaction round, token sawtooth, gold-write labels).</p>")


def _identity(item: dict, facts) -> str:
    keys = ("episode_id", "domain", "task", "policy", "r", "seed")
    return _kv_table([(k, item.get(k, "")) for k in keys] + [(k, item.get(k, "")) for k in facts])


def _right(cell: str) -> str:
    return {"True": "right", "False": "WRONG"}.get(cell, cell)


def failure_packet(item: dict, instructions: list, gold: list, leaves: list,
                   calls: list, history: list) -> str:
    """HTML packet for one failed episode: facts, instructions, gold writes with each leaf's
    gold and agent value, the agent's write calls, the transcript, a viewer link."""
    writes = []
    for g in gold:
        rows = "".join(
            f"<tr><td><code>{esc(lf['leaf'])}</code></td><td><code>{esc(lf['gold_value'])}"
            f"</code></td><td><code>{esc(lf['agent_value'] or '(not passed)')}</code></td>"
            f"<td>{esc(_right(lf['right_primary']))}</td></tr>"
            for lf in leaves if lf["gold_index"] == g["gold_index"])
        writes.append(
            f"<h3>gold write {esc(g['gold_index'])}: <code>{esc(g['tool'])}</code> "
            f"({esc(g['primary_key'])} = {esc(g['primary_value'])}) "
            f"<span class=\"{esc(g['label'])}\">{esc(g['label'])}</span></h3>"
            f"<table><tr><th>leaf</th><th>gold</th><th>agent</th><th></th></tr>{rows}</table>")
    call_rows = "".join(
        f"<tr><td>{esc(c['call_index'])}</td><td>{esc(c['message_index'])}</td>"
        f"<td><code>{esc(c['tool'])}</code></td><td><code>{esc(c['arguments'])}</code></td>"
        f"<td class=\"{esc(c['label'])}\">{esc(c['label'])}</td><td>{esc(c['gold_index'])}</td>"
        "</tr>" for c in calls)
    body = f"""<h1>Failure {esc(item['item_id'])}</h1>
<p class="muted">Give this episode one primary <b>code</b> (F01-F11), optionally a
<b>secondary_code</b>, and <b>context_loss</b> = yes / no / unclear in <code>sheet.csv</code>
(row {esc(item['item_id'])}). See GUIDELINES.md.</p>
{_viewer_link(item)}
<section id="episode"><h2>Episode</h2>{_identity(item, EPISODE_FACTS)}</section>
<section id="instructions"><h2>Customer instructions</h2>
{_instructions_html(instructions)}</section>
<section id="writes"><h2>Gold writes</h2>{''.join(writes) or '<p class="muted">none</p>'}</section>
<section id="agent-writes"><h2>The agent's write calls</h2>
<table><tr><th>call</th><th>message #</th><th>tool</th><th>arguments</th><th>label</th>
<th>gold write</th></tr>{call_rows}</table></section>
<section id="transcript"><h2>Transcript</h2>{transcript_html(history)}</section>"""
    return page(f"Failure {item['item_id']}", body)


def spotcheck_packet(item: dict, instructions: list, history: list) -> str:
    """HTML packet for one spot-check episode: the simulator's instructions, the transcript
    (customer turns are what to check) and a viewer link. No outcome is shown."""
    body = f"""<h1>Simulator spot-check {esc(item['item_id'])}</h1>
<p class="muted">Did the simulated customer depart from its instructions? Fill
<b>sim_error</b> = yes / no, and if yes <b>sim_error_type</b> (S1-S7) and
<b>affects_outcome</b> = yes / no / unclear, in <code>sheet.csv</code> (row
{esc(item['item_id'])}). See GUIDELINES.md.</p>
{_viewer_link(item)}
<section id="episode"><h2>Episode</h2>{_identity(item, ("termination",))}</section>
<section id="instructions"><h2>The customer's instructions</h2>
{_instructions_html(instructions)}</section>
<section id="transcript"><h2>Transcript</h2>{transcript_html(history)}</section>"""
    return page(f"Spot-check {item['item_id']}", body)


def _by_episode(rows: list) -> dict:
    out = {}
    for r in rows:
        out.setdefault(r["episode_id"], []).append(r)
    return out


def _common(out: Path, sample: list, run, viewer: bool) -> None:
    for item in sample:
        item["packet"] = f"packets/{item['item_id']}.html"
        item["viewer"] = f"viewer/{item['episode_id']}.html" if viewer else ""
        if viewer:
            _viewer_page(run, item["episode_id"], out / "annotators" / item["viewer"])
    if GUIDELINES.exists():
        _write_text(out / "annotators" / "GUIDELINES.md", GUIDELINES.read_text(encoding="utf-8"))


def _manifest(kind, run, seed, quotas, key, pool, sample, n_episodes) -> dict:
    avail = Counter(r[key] for r in pool)
    drawn = Counter(r[key] for r in sample)
    return {"kind": kind, "run": Path(run).name, "seed": seed, "stratified_by": key,
            "quotas": quotas, "available": {k: avail.get(k, 0) for k in quotas},
            "drawn": {k: drawn.get(k, 0) for k in quotas}, "n_episodes": n_episodes,
            "n_items": len(sample)}


def build_failure_sample(run, out, n: int = N_FAILURES, seed: int = SEED,
                         viewer: bool = True) -> dict:
    """From results/<run>/eval/*.csv (+ episodes/ for transcripts and viewer pages):
    out/annotators/{sheet.csv, packets/E*.html, viewer/*.html, GUIDELINES.md}, out/manifest.json."""
    run, out = Path(run), Path(out)
    ev = run / "eval"
    episodes = read_csv(ev / "episodes.csv")
    gold = _by_episode(read_csv(ev / "gold_writes.csv"))
    leaves = _by_episode(read_csv(ev / "leaves.csv"))
    calls = _by_episode(read_csv(ev / "agent_writes.csv"))
    sample = sample_failures(episodes, n, seed)
    _common(out, sample, run, viewer)
    for item in sample:
        e = item["episode_id"]
        _write_text(out / "annotators" / item["packet"], failure_packet(
            item, _instructions_for(item["domain"], item["task"]), gold.get(e, []),
            leaves.get(e, []), calls.get(e, []), _history(run, e)))
    write_csv(out / "annotators" / "sheet.csv", FAILURE_SHEET_COLUMNS, sample)
    failed = [r for r in episodes if str(r["success"]) == "0"]
    m = _manifest("failures", run, seed, even_quotas(POLICIES, n), "policy", failed, sample,
                  len(episodes))
    _write_json(out / "manifest.json", m)
    return m


def build_spotcheck(run, out, n: int = N_SPOTCHECK, seed: int = SEED,
                    viewer: bool = True) -> dict:
    """The simulator spot-check sheet: out/annotators/{sheet.csv, packets/P*.html, viewer/},
    out/manifest.json."""
    run, out = Path(run), Path(out)
    episodes = read_csv(run / "eval" / "episodes.csv")
    sample = sample_spotcheck(episodes, n, seed)
    _common(out, sample, run, viewer)
    for item in sample:
        _write_text(out / "annotators" / item["packet"], spotcheck_packet(
            item, _instructions_for(item["domain"], item["task"]),
            _history(run, item["episode_id"])))
    write_csv(out / "annotators" / "sheet.csv", SPOTCHECK_SHEET_COLUMNS, sample)
    m = _manifest("spotcheck", run, seed, even_quotas(DOMAINS, n), "domain", episodes, sample,
                  len(episodes))
    _write_json(out / "manifest.json", m)
    return m
