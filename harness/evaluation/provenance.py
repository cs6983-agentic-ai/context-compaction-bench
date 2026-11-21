"""Provenance labels for gold-write leaves (FP2 §2.5 "Argument error by provenance"; spec
§6.10 Provenance, Same-customer confusion; §14 regression).

Ported from analysis/feasibility/scripts/provenance.py (+ common.py), which stays the
reference: instruction_labels + domain_report reproduce analysis/feasibility/out/provenance.json
exactly (every domain block; the Q4 tool_output_tokens_cl100k block is token sizes, not
provenance, and is not ported).

Leaves are matching.compare_args leaves: same order, count (1,173 over all gold writes) and
`arg` join key as leaves.csv. Each row carries gold_index (position in the `gold` list passed,
i.e. effective gold order in the evaluator), leaf_index and leaf (path), so rows join
leaves.csv 1:1 on (gold_index, leaf_index).

Instruction-level label (method names), per leaf:
  user     the value occurs in the user-scenario instructions (in_text; `user_fuzzy` if only
           after paraphrase expansion: "May 26", "5/26", "tomorrow", enum "one_way"→"one way")
  tool     it occurs as a key or leaf of a read-tool output (leaf_values) reachable in the
           episode: the gold-trajectory reads, executed in order with the writes interleaved;
           the customer's records on the initial DB (= the harness preload); airline direct
           and one-stop searches on the gold legs' airports and dates
  both     user and tool;  derived  neither (computed amounts, ...)
  tool_source  preload (in a preload output) | fetched (only in other outputs) | None
  low_info     bool, enum (cabin, flight_type, insurance, reason) or integer |x| ≤ 10 not an
               amount; excluded from the provenance analysis
Text matching keeps the reference's normalization (lower-case, whitespace collapsed, "#"
stripped, numbers canonicalized to ≤ 2 dp, word boundaries). It is containment in free text,
not leaf equality, so it does not use matching.norm_scalar; CustomerIndex, which compares leaf
values, does.

τ² is imported lazily: the text-matching functions and CustomerIndex.build are pure.
"""
import re
from datetime import date

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]
ENUM_ARGS = {"cabin", "flight_type", "insurance", "reason"}
TODAY = date(2024, 5, 15)          # τ²'s simulated "today" (airline policy); "tomorrow" = +1
INSTRUCTION_LABELS = ("user", "tool", "both", "derived")
TOOL_SOURCES = ("preload", "fetched")
_NUMERIC = re.compile(r"-?\d+(\.\d+)?")
_NUMBER_IN_TEXT = re.compile(r"\$?\d[\d,]*(?:\.\d+)?")


# --------------------------------------------------------------------------- #
# Text matching (pure)
# --------------------------------------------------------------------------- #
def norm_text(s) -> str:
    """Lower-case, strip, collapse whitespace."""
    return re.sub(r"\s+", " ", str(s).strip().lower())


def norm_num(x):
    """Canonical number string ("1,250.50" → "1250.5", "$500.00" → "500"), or None."""
    try:
        f = float(str(x).replace(",", "").replace("$", ""))
    except ValueError:
        return None
    return ("%.2f" % f).rstrip("0").rstrip(".")


def text_index(text: str) -> tuple:
    """(normalized text, set of canonical numbers in it) for in_text."""
    t = norm_text(text)
    nums = {norm_num(m) for m in _NUMBER_IN_TEXT.findall(t)}
    nums.discard(None)
    return t, nums


def _key(value) -> str:
    return norm_text(value).lstrip("#")


def _is_number(value) -> bool:
    return not isinstance(value, bool) and norm_num(value) is not None \
        and bool(_NUMERIC.fullmatch(_key(value)))


def _date_variants(s: str) -> set:
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", s)
    if not m:
        return set()
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    mn = MONTHS[mo - 1]
    out = {f"{mn} {d}", f"{mn} {d}th", f"{mn} {d}st", f"{mn} {d}nd", f"{mn} {d}rd",
           f"{d} {mn}", f"{mo}/{d}"}
    if (date(y, mo, d) - TODAY).days == 1:
        out.add("tomorrow")
    return out


def in_text(value, index: tuple, fuzzy: bool = False) -> bool:
    """Does `value` occur in the indexed text? Numbers match whole numbers only; strings
    match on word boundaries ("#" optional); booleans never match. fuzzy also accepts
    paraphrases (_date_variants, "_" → " " / "-" / "")."""
    t, nums = index
    if isinstance(value, bool):
        return False
    s = _key(value)
    if not s:
        return False
    if _NUMERIC.fullmatch(s):
        return norm_num(s) in nums
    if re.search(r"(?<![a-z0-9])#?" + re.escape(s) + r"(?![a-z0-9])", t):
        return True
    if not fuzzy:
        return False
    variants = {s.replace("_", " "), s.replace("_", "-"), s.replace("_", "")} | _date_variants(s)
    return any(re.search(r"(?<![a-z0-9])" + re.escape(v) + r"(?![a-z0-9])", t)
               for v in variants if v)


def leaf_values(obj, out: set = None) -> set:
    """Keys and scalar leaves of a parsed tool output, normalized; numbers also as "num:<n>"."""
    out = set() if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(_key(k))
            leaf_values(v, out)
    elif isinstance(obj, list):
        for v in obj:
            leaf_values(v, out)
    elif obj is not None:
        out.add(_key(obj))
        n = norm_num(obj) if not isinstance(obj, bool) else None
        if n is not None:
            out.add("num:" + n)
    return out


def in_values(value, values: set) -> bool:
    """Does `value` occur in a leaf_values set (numbers compared as numbers)?"""
    return (("num:" + norm_num(value)) if _is_number(value) else _key(value)) in values


def _short_key(arg: str) -> str:
    return arg.split(".")[-1].rstrip("[]")


def is_low_info(arg: str, value) -> bool:
    """bool, enum argument, or integer |x| ≤ 10 that is not an amount (arg = join key)."""
    key = _short_key(arg)
    if isinstance(value, bool) or key in ENUM_ARGS:
        return True
    if not _is_number(value):
        return False
    f = float(_key(value))
    return f.is_integer() and abs(f) <= 10 and key != "amount"


def label_leaf(arg: str, value, text: tuple, *, preload: set, gold_reads: set,
               other: set) -> dict:
    """Instruction-level label of one leaf. text: text_index of the instructions; preload,
    gold_reads, other: leaf_values of the preload outputs, the gold-trajectory reads, and
    every other reachable output (flight searches)."""
    in_pre = in_values(value, preload)
    in_gold = in_values(value, gold_reads)
    in_tool = in_pre or in_gold or in_values(value, other)
    exact = in_text(value, text)
    fuzzy = (not exact) and in_text(value, text, fuzzy=True)
    user = exact or fuzzy
    label = "both" if user and in_tool else "user" if user else "tool" if in_tool else "derived"
    return {"label": label, "user_exact": exact, "user_fuzzy": fuzzy,
            "in_tool_gold_reads": in_gold, "in_tool": in_tool,
            "low_info": is_low_info(arg, value),
            "tool_source": "preload" if in_pre else "fetched" if in_tool else None}
