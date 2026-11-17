"""Shared stdlib-only helpers for the tau2 feasibility analysis.

All functions take explicit paths (the cloned repo is treated as untrusted data).
"""
import json
import re
from pathlib import Path

DOMAINS = ["airline", "retail"]


def domain_dir(repo: Path, domain: str) -> Path:
    return Path(repo) / "data" / "tau2" / "domains" / domain


def load_tasks(repo: Path, domain: str):
    return json.loads((domain_dir(repo, domain) / "tasks.json").read_text())


def load_splits(repo: Path, domain: str):
    return json.loads((domain_dir(repo, domain) / "split_tasks.json").read_text())


def load_db(repo: Path, domain: str):
    return json.loads((domain_dir(repo, domain) / "db.json").read_text())


def tool_types(repo: Path, domain: str) -> dict:
    """Parse @is_tool(ToolType.X) decorators from tools.py -> {tool_name: TYPE}."""
    src = (Path(repo) / "src" / "tau2" / "domains" / domain / "tools.py").read_text()
    out = {}
    for m in re.finditer(r"^\s*@is_tool\(ToolType\.(\w+)\)\s*\n\s*def (\w+)\(", src, re.M):
        out[m.group(2)] = m.group(1)
    return out


def write_tools(repo: Path, domain: str) -> set:
    return {k for k, v in tool_types(repo, domain).items() if v == "WRITE"}


def gold_actions(task):
    ec = task.get("evaluation_criteria") or {}
    return ec.get("actions") or []


def instructions_text(task) -> str:
    us = task.get("user_scenario") or {}
    ins = us.get("instructions")
    if isinstance(ins, str):
        return ins
    if not ins:
        return ""
    parts = []
    for k in ["reason_for_call", "known_info", "unknown_info", "task_instructions"]:
        if ins.get(k):
            parts.append(str(ins[k]))
    if us.get("persona"):
        parts.append(str(us["persona"]))
    return "\n".join(parts)


def task_user_id(task, db, domain):
    """Identify the customer of a task.

    Priority: (1) user_id argument in any gold action; (2) explicit user id in the
    instructions text that exists in the DB; (3) reservation/order ids in gold-action
    args or instructions resolved to their owner via the DB; (4) retail name+zip /
    email lookup in the DB. Returns (user_id or None, method).
    """
    users = db["users"]
    for a in gold_actions(task):
        uid = a.get("arguments", {}).get("user_id")
        if uid and uid in users:
            return uid, "gold_arg_user_id"
    text = instructions_text(task)
    for tok in re.findall(r"[a-z]+_[a-z]+_\d+", text):
        if tok in users:
            return tok, "instructions_user_id"
    if domain == "airline":
        res = db["reservations"]
        cands = [a.get("arguments", {}).get("reservation_id") for a in gold_actions(task)]
        cands += re.findall(r"\b[A-Z0-9]{6}\b", text)
        for c in cands:
            if c and c in res:
                return res[c]["user_id"], "reservation_owner"
    else:
        orders = db["orders"]
        cands = [a.get("arguments", {}).get("order_id") for a in gold_actions(task)]
        cands += ["#" + x for x in re.findall(r"#?(W\d{7})", text)]
        for c in cands:
            if c and c in orders:
                return orders[c]["user_id"], "order_owner"
        for a in gold_actions(task):
            args = a.get("arguments", {})
            if a["name"] == "find_user_id_by_name_zip":
                for uid, u in users.items():
                    n = u["name"]
                    if (n["first_name"].lower() == str(args.get("first_name", "")).lower()
                            and n["last_name"].lower() == str(args.get("last_name", "")).lower()
                            and u["address"]["zip"] == str(args.get("zip"))):
                        return uid, "name_zip_lookup"
            if a["name"] == "find_user_id_by_email":
                for uid, u in users.items():
                    if u["email"].lower() == str(args.get("email", "")).lower():
                        return uid, "email_lookup"
    return None, "unknown"


def touched_records(task, domain, write_set):
    """DB record keys touched by gold write actions (reservation/order/user-level)."""
    recs = set()
    for a in gold_actions(task):
        if a["name"] not in write_set:
            continue
        args = a.get("arguments", {})
        if domain == "airline":
            if "reservation_id" in args:
                recs.add(("reservation", args["reservation_id"]))
            if a["name"] == "book_reservation":
                # new reservation; touches the user's payment methods (gift card / cert balance)
                for p in args.get("payment_methods", []):
                    recs.add(("payment", args.get("user_id"), p.get("payment_id")))
                for f in args.get("flights", []):
                    recs.add(("flight_seats", f.get("flight_number"), f.get("date")))
            if a["name"] == "send_certificate":
                recs.add(("user_certs", args.get("user_id")))
            if a["name"] in ("update_reservation_flights", "update_reservation_baggages"):
                if args.get("payment_id"):
                    recs.add(("payment", "?", args.get("payment_id")))
            if a["name"] == "update_reservation_flights":
                for f in args.get("flights", []):
                    recs.add(("flight_seats", f.get("flight_number"), f.get("date")))
        else:
            if "order_id" in args:
                recs.add(("order", args["order_id"]))
            if a["name"] == "modify_user_address":
                recs.add(("user_address", args.get("user_id")))
            pm = args.get("payment_method_id")
            if pm and pm.startswith("gift_card"):
                recs.add(("payment", pm))
    return recs
