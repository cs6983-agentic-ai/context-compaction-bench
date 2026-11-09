"""Q1 (task inventory) + Q2 (same-user chaining feasibility).

Usage: python -I inventory_and_chains.py <repo_dir> <out_dir>
Writes <out_dir>/inventory.json and <out_dir>/chains.json.
"""
import itertools
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DOMAINS, gold_actions, load_db, load_splits, load_tasks,  # noqa: E402
                    task_user_id, tool_types, touched_records, write_tools)


def main(repo, out):
    repo, out = Path(repo), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    inv, chains_out = {}, {}
    for d in DOMAINS:
        tasks = load_tasks(repo, d)
        splits = load_splits(repo, d)
        db = load_db(repo, d)
        tt = tool_types(repo, d)
        ws = write_tools(repo, d)
        n_write = Counter()
        write_tasks, users = [], {}
        id_methods = Counter()
        wcounts = []
        for t in tasks:
            acts = gold_actions(t)
            wa = [a for a in acts if a["name"] in ws]
            wcounts.append(len(wa))
            for a in wa:
                n_write[a["name"]] += 1
            uid, meth = task_user_id(t, db, d)
            users[t["id"]] = uid
            id_methods[meth] += 1
            if wa:
                write_tasks.append(t["id"])
        has_init = sum(1 for t in tasks if t.get("initial_state"))
        inv[d] = {
            "n_tasks": len(tasks),
            "splits": {k: len(v) for k, v in splits.items()},
            "tool_types": tt,
            "write_tools": sorted(ws),
            "tasks_with_write": len(write_tasks),
            "tasks_with_no_actions": sum(1 for t in tasks if not gold_actions(t)),
            "write_action_counts": dict(n_write),
            "total_write_actions": sum(n_write.values()),
            "writes_per_task_hist": dict(Counter(wcounts)),
            "tasks_with_initial_state": has_init,
            "user_id_methods": dict(id_methods),
            "reward_basis": dict(Counter(tuple(sorted((t.get("evaluation_criteria") or {}).get("reward_basis") or [])) for t in tasks).most_common()) if False else
            {",".join(sorted(k)): v for k, v in Counter(tuple((t.get("evaluation_criteria") or {}).get("reward_basis") or []) for t in tasks).items()},
        }

        # ---- Q2 chaining
        by_user = defaultdict(list)
        for t in tasks:
            if users[t["id"]]:
                by_user[users[t["id"]]].append(t["id"])
        size_hist = Counter(len(v) for v in by_user.values())
        tmap = {t["id"]: t for t in tasks}
        recs = {tid: touched_records(tmap[tid], d, ws) for tid in tmap}

        def conflict(group):
            # pairwise overlap on reservation/order/payment/user-level records
            for a, b in itertools.combinations(group, 2):
                ov = recs[a] & recs[b]
                # flight seat counts only conflict mildly; keep them separate
                hard = {r for r in ov if r[0] not in ("flight_seats",)}
                if hard:
                    return sorted(map(str, hard))
            return None

        same_user_pairs, same_user_conf = [], []
        for u, tids in by_user.items():
            for a, b in itertools.combinations(sorted(tids, key=int), 2):
                c = conflict([a, b])
                (same_user_conf if c else same_user_pairs).append((a, b, u, c))
        # Greedy disjoint packing of same-user chains (each task used once): prefer 3-chains
        used = set()
        chains3, chains2 = [], []
        for u, tids in sorted(by_user.items()):
            tids = sorted(tids, key=int)
            free = [t for t in tids if t not in used]
            for combo in itertools.combinations(free, 3):
                if any(x in used for x in combo):
                    continue
                if not conflict(list(combo)):
                    chains3.append(list(combo)); used.update(combo)
            free = [t for t in tids if t not in used]
            for combo in itertools.combinations(free, 2):
                if any(x in used for x in combo):
                    continue
                if not conflict(list(combo)):
                    chains2.append(list(combo)); used.update(combo)
        # Cross-user chains (consecutive-customer framing): random conflict-free pairs/triples
        rng = random.Random(0)
        all_ids = [t["id"] for t in tasks]
        cross2, cross3 = [], []
        tries = 0
        while len(cross2) < 200 and tries < 20000:
            tries += 1
            a, b = rng.sample(all_ids, 2)
            if users[a] == users[b]:
                continue
            if not conflict([a, b]):
                cross2.append([a, b])
        tries = 0
        while len(cross3) < 200 and tries < 20000:
            tries += 1
            g = rng.sample(all_ids, 3)
            if len({users[x] for x in g}) < 3:
                continue
            if not conflict(g):
                cross3.append(g)
        # how many cross-user pairs conflict at all?
        n_pairs = n_conf = 0
        for a, b in itertools.combinations(all_ids, 2):
            if users[a] == users[b]:
                continue
            n_pairs += 1
            if conflict([a, b]):
                n_conf += 1
        chains_out[d] = {
            "users_with_tasks": len(by_user),
            "unidentified_tasks": [t for t, u in users.items() if not u],
            "tasks_per_user_hist": dict(sorted(size_hist.items())),
            "users_ge2": sum(1 for v in by_user.values() if len(v) >= 2),
            "users_ge3": sum(1 for v in by_user.values() if len(v) >= 3),
            "multi_task_users": {u: v for u, v in by_user.items() if len(v) >= 2},
            "same_user_pairs_total": len(same_user_pairs) + len(same_user_conf),
            "same_user_pairs_conflict_free": len(same_user_pairs),
            "same_user_pairs_conflicting": [(a, b, u, c) for a, b, u, c in same_user_conf],
            "greedy_disjoint_same_user_3chains": chains3,
            "greedy_disjoint_same_user_2chains": chains2,
            "cross_user_pairs_total": n_pairs,
            "cross_user_pairs_conflicting": n_conf,
            "cross_user_2chains_sample": cross2,
            "cross_user_3chains_sample": cross3,
            "task_user": users,
        }
    (out / "inventory.json").write_text(json.dumps(inv, indent=1))
    (out / "chains.json").write_text(json.dumps(chains_out, indent=1))
    for d in DOMAINS:
        i, c = inv[d], chains_out[d]
        print(f"== {d}: tasks={i['n_tasks']} splits={i['splits']} with_write={i['tasks_with_write']} "
              f"no_actions={i['tasks_with_no_actions']} total_writes={i['total_write_actions']}")
        print("   write tools:", i["write_tools"])
        print("   write counts:", i["write_action_counts"], "hist:", i["writes_per_task_hist"])
        print("   user id methods:", i["user_id_methods"], "initial_state:", i["tasks_with_initial_state"])
        print("   reward_basis:", i["reward_basis"])
        print(f"   users={c['users_with_tasks']} hist={c['tasks_per_user_hist']} ge2={c['users_ge2']} ge3={c['users_ge3']}"
              f" unidentified={c['unidentified_tasks']}")
        print(f"   same-user pairs total={c['same_user_pairs_total']} conflict_free={c['same_user_pairs_conflict_free']}")
        print(f"   greedy disjoint 3-chains={len(c['greedy_disjoint_same_user_3chains'])} 2-chains={len(c['greedy_disjoint_same_user_2chains'])}")
        print(f"   cross-user pairs={c['cross_user_pairs_total']} conflicting={c['cross_user_pairs_conflicting']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
