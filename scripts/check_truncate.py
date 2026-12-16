"""Check truncate.py's assumptions on saved runs (PREREG amendment A5, D69). Prints counts; exits 1
on a violation.

    python -m scripts.check_truncate results/<run> [results/<run> ...]

Per complete episode: the step rule puts τ²'s cap at the episode's end exactly when it
ended at max_steps / too_many_errors, so cutting at the run's own max_steps is the identity;
each model call's history_len is its reply's message index; the trace holds only known
record kinds and cut_rounds 0; Σ kept model-call usage equals end.agent_usage (what a cut
episode's synthesized end falls back to).
"""

import collections
import sys

from harness.evaluation.measures import EpisodeMeasures
from harness.evaluation.run_eval import complete_episodes
from harness.evaluation.truncate import cut_point, truncate_episode
from harness.tau2_adapter import load_simulation
from harness.trace import read_trace

KINDS = {"meta", "model_call", "compaction", "summarizer_call", "early_end", "end"}


def check(runs) -> int:
    n, bad, cap_at = 0, [], collections.Counter()
    for run in runs:
        for sp, tp in complete_episodes(run):
            n += 1
            records, sim = read_trace(tp), load_simulation(sp)
            meta, end, msgs = records[0], records[-1], sim.messages
            eid = meta["episode_id"]
            cut = cut_point(msgs, meta["preload_msgs"], meta["max_steps"])
            capped = end["termination"] in ("max_steps", "too_many_errors")
            if (cut is not None) != capped or (cut and cut != (len(msgs), end["termination"])):
                bad.append((eid, "cap point", cut, len(msgs), end["termination"]))
            if capped and cut:
                live = msgs[meta["preload_msgs"] :]  # a run of tool results is one step
                steps = sum(
                    not (m.role == "tool" and i and live[i - 1].role == "tool")
                    for i, m in enumerate(live)
                )
                cap_at[(end["termination"], steps)] += 1
            if truncate_episode(records, sim, meta["max_steps"]) != (records, sim):
                bad.append((eid, "not identity"))
            for r in records:
                if (
                    r["kind"] == "model_call"
                    and not r.get("error")
                    and msgs[r["history_len"]].role != "assistant"
                ):
                    bad.append((eid, "history_len", r["call"]))
            if {r["kind"] for r in records} - KINDS or (end.get("cut_rounds") or 0):
                bad.append((eid, "kinds/cut_rounds"))
            summed = EpisodeMeasures(records[:-1] + [{"kind": "end"}], sim).usage()
            if {k: end["agent_usage"][k] for k in ("prompt_tokens", "completion_tokens")} != {
                "prompt_tokens": summed["agent_prompt_tokens"],
                "completion_tokens": summed["agent_completion_tokens"],
            }:
                bad.append((eid, "usage sum"))
    print(f"{n} episodes; capped endings by (termination, last step): {dict(cap_at)}")
    print(f"{len(bad)} violations")
    for b in bad[:50]:
        print(" ", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(check(sys.argv[1:]))
