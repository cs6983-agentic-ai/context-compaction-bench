"""Q3: gold replay for chained sessions, using the repo's Environment + EnvironmentEvaluator.

Run with the repo venv (needs tau2 importable), from a neutral cwd:
  <repo>/.venv/bin/python replay_chains.py <repo_dir> <out_dir> [n_cross_per_len]

For every chain (strict same-user chains from chain_independence.json + random
cross-user 2-/3-chains):
  * SEQ: one env, apply gold actions of t1..tk in order (record exceptions)
  * ISO: each task alone on a fresh env -> per-task diff vs initial DB
  * COMPOSE: apply per-task diffs in order to the initial DB (numeric fields as
    deltas, list appends merged, newly-created ids remapped to the next free id)
  * check SEQ == COMPOSE; SEQ(forward) == SEQ(reversed) (order sensitivity)
  * EnvironmentEvaluator on a synthetic chain Task (actions = union, reward_basis DB)
    with a trajectory synthesised from the SEQ tool calls -> reward should be 1.0
Also replays every single task through EnvironmentEvaluator (sanity baseline).
"""
import copy
import json
import random
import sys
from pathlib import Path

from loguru import logger

logger.remove()

from tau2.data_model.message import AssistantMessage, ToolCall  # noqa: E402
from tau2.data_model.tasks import Task  # noqa: E402
from tau2.domains.airline import environment as air_env  # noqa: E402
from tau2.domains.retail import environment as ret_env  # noqa: E402
from tau2.evaluator.evaluator_env import EnvironmentEvaluator  # noqa: E402

ENVS = {"airline": air_env, "retail": ret_env}
NEW_ID_POOLS = {
    "reservations": ["HATHAT", "HATHAU", "HATHAV"],
    "payment_methods": [f"certificate_{i}" for i in (3221322, 3221323, 3221324)],
}


def fresh_env(mod, db0):
    return mod.get_environment(db=copy.deepcopy(db0))


def apply_actions(env, actions, prefix):
    errs, msgs = [], []
    for i, a in enumerate(actions):
        tc = ToolCall(id=f"{prefix}_{i}", name=a.name, arguments=a.arguments, requestor=a.requestor)
        tm = env.get_response(tc)
        if tm.error:
            errs.append((a.name, tm.content[:200]))
        msgs += [AssistantMessage(role="assistant", content=None, tool_calls=[tc]), tm]
    return errs, msgs


# ---------- diff / compose ----------
def diff(base, new, path=()):
    ops = []
    if isinstance(base, dict) and isinstance(new, dict):
        for k in base:
            if k not in new:
                ops.append(("del", path + (k,), None))
            else:
                ops += diff(base[k], new[k], path + (k,))
        for k in new:
            if k not in base:
                ops.append(("add", path + (k,), copy.deepcopy(new[k])))
        return ops
    if base == new:
        return ops
    if isinstance(base, (int, float)) and isinstance(new, (int, float)) and not isinstance(base, bool):
        return [("num", path, new - base)]
    if isinstance(base, list) and isinstance(new, list) and new[:len(base)] == base:
        return [("append", path, copy.deepcopy(new[len(base):]))]
    return [("set", path, copy.deepcopy(new))]


def rename(obj, m):
    if isinstance(obj, str):
        return m.get(obj, obj)
    if isinstance(obj, list):
        return [rename(x, m) for x in obj]
    if isinstance(obj, dict):
        return {m.get(k, k): rename(v, m) for k, v in obj.items()}
    return obj


def get_parent(d, path):
    for k in path[:-1]:
        d = d[k]
    return d


def compose(db0, diffs):
    state = copy.deepcopy(db0)
    conflicts = []
    touched = {}
    for ti, ops in enumerate(diffs):
        m = {}
        # remap newly added ids that collide with ids already created by earlier tasks
        for op, p, v in ops:
            if op == "add" and len(p) >= 2 and p[-2] in NEW_ID_POOLS:
                parent = get_parent(state, p)
                if p[-1] in parent:
                    free = [x for x in NEW_ID_POOLS[p[-2]] if x not in parent and x not in m.values()]
                    if not free:
                        conflicts.append(("id_pool_exhausted", p)); continue
                    m[p[-1]] = free[0]
        for op, p, v in ops:
            p2 = tuple(rename(list(p), m))
            v2 = rename(v, m)
            key = p2
            if op in ("set",) and key in touched and touched[key] != ti:
                conflicts.append(("set_set", p2))
            touched[key] = ti
            parent = get_parent(state, p2)
            if op == "del":
                parent.pop(p2[-1], None)
            elif op in ("add", "set"):
                parent[p2[-1]] = v2
            elif op == "num":
                parent[p2[-1]] = parent[p2[-1]] + v2
            elif op == "append":
                parent[p2[-1]] = parent[p2[-1]] + v2
    return state, conflicts


def first_diff_paths(a, b, path=(), out=None, limit=5):
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            if k not in a or k not in b:
                out.append(path + (k,))
            else:
                first_diff_paths(a[k], b[k], path + (k,), out, limit)
    elif a != b:
        out.append(path)
    return out


def chain_task(tasks, cid):
    acts = []
    for t in tasks:
        acts += t.evaluation_criteria.actions or []
    return Task.model_validate({
        "id": cid,
        "user_scenario": {"instructions": "\n\n".join(str(t.user_scenario.instructions) for t in tasks)},
        "evaluation_criteria": {"actions": [a.model_dump() for a in acts], "reward_basis": ["DB"]},
    })


def main(repo, out, n_cross):
    repo, out = Path(repo), Path(out)
    ci = json.loads((out / "chain_independence.json").read_text())
    ch = json.loads((out / "chains.json").read_text())
    results = {}
    rng = random.Random(1)
    for d, mod in ENVS.items():
        tasks = {t.id: t for t in mod.get_tasks("base")}
        db0 = mod.get_environment().tools.db  # loaded from disk
        db0 = copy.deepcopy(db0)
        base_dump = db0.model_dump()
        # ---- single-task baseline
        single = {"n": 0, "reward1": 0, "gold_action_errors": {}}
        iso_diff, iso_err = {}, {}
        for tid, t in tasks.items():
            env = fresh_env(mod, db0)
            errs, msgs = apply_actions(env, t.evaluation_criteria.actions or [], f"s{tid}")
            iso_err[tid] = errs
            iso_diff[tid] = diff(base_dump, env.tools.db.model_dump())
            r = EnvironmentEvaluator.calculate_reward(
                environment_constructor=mod.get_environment, task=t, full_trajectory=msgs)
            single["n"] += 1
            single["reward1"] += int(r.reward == 1.0)
            if errs:
                single["gold_action_errors"][tid] = errs
        # ---- chains
        chains = [("same_user", c) for c in ci[d]["chainable_pairs"] + ci[d]["chainable_triples"]]
        users = ch[d]["task_user"]
        ids = list(tasks)
        for L in (2, 3):
            got = 0
            while got < n_cross:
                c = rng.sample(ids, L)
                if len({users[x] for x in c}) < L:
                    continue
                chains.append((f"cross_user_{L}", c)); got += 1
        rows = []
        for kind, c in chains:
            env = fresh_env(mod, db0)
            seq_errs, msgs = [], []
            for tid in c:
                e, m = apply_actions(env, tasks[tid].evaluation_criteria.actions or [], f"c{tid}")
                seq_errs += [(tid,) + x for x in e]
                msgs += m
            seq = env.tools.db.model_dump()
            env_r = fresh_env(mod, db0)
            for tid in reversed(c):
                apply_actions(env_r, tasks[tid].evaluation_criteria.actions or [], f"r{tid}")
            rev_equal = env_r.tools.db.model_dump() == seq
            comp, conflicts = compose(base_dump, [iso_diff[t] for t in c])
            comp_equal = comp == seq
            ct = chain_task([tasks[t] for t in c], "chain_" + "_".join(c))
            r = EnvironmentEvaluator.calculate_reward(
                environment_constructor=mod.get_environment, task=ct, full_trajectory=msgs)
            new_seq_errs = [e for e in seq_errs if (e[1], e[2]) not in [tuple(x) for x in iso_err[e[0]]]]
            rows.append({
                "kind": kind, "chain": c, "seq_eq_compose": comp_equal, "fwd_eq_rev": rev_equal,
                "evaluator_reward": r.reward, "compose_conflicts": [str(x) for x in conflicts],
                "chain_only_gold_errors": new_seq_errs,
                "diff_paths": [list(map(str, p)) for p in first_diff_paths(comp, seq)] if not comp_equal else [],
            })
        results[d] = {"single": single, "chains": rows}
        print(f"== {d}: single-task evaluator reward==1: {single['reward1']}/{single['n']}; "
              f"tasks whose gold actions raise errors in isolation: {len(single['gold_action_errors'])}")
        for tid, e in single["gold_action_errors"].items():
            print("    iso-error", tid, e)
        for kind in sorted({r_["kind"] for r_ in rows}):
            rr = [x for x in rows if x["kind"] == kind]
            print(f"   {kind}: n={len(rr)} seq==compose {sum(x['seq_eq_compose'] for x in rr)} "
                  f"fwd==rev {sum(x['fwd_eq_rev'] for x in rr)} evaluator=1.0 {sum(x['evaluator_reward'] == 1.0 for x in rr)} "
                  f"chain-only gold errors {sum(bool(x['chain_only_gold_errors']) for x in rr)}")
        for x in rows:
            if not (x["seq_eq_compose"] and x["fwd_eq_rev"] and x["evaluator_reward"] == 1.0) or x["chain_only_gold_errors"] or x["compose_conflicts"]:
                print("    FLAG", x["kind"], x["chain"], "compose", x["seq_eq_compose"], "rev", x["fwd_eq_rev"],
                      "eval", x["evaluator_reward"], x["compose_conflicts"][:2], x["chain_only_gold_errors"][:2], x["diff_paths"][:3])
    (out / "replay_chains.json").write_text(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 20)
