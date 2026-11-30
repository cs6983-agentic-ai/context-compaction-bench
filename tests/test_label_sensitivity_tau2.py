"""label_sensitivity.ZERO_CHARGE against τ²: replaying the gold actions of every airline study
task, the effective gold writes that carry a payment_id but record no payment (and change no
gift-card balance) are exactly the listed zero-charge update_reservation_baggages writes
(fp4-35k.26, DEVIATIONS D62). No LLM calls."""
import pytest

pytest.importorskip("tau2")

from tau2.data_model.message import ToolCall  # noqa: E402

from analysis.study import label_sensitivity as ls  # noqa: E402
from harness import tau2_adapter as t  # noqa: E402
from harness.episode import effective_gold_writes, study_tasks  # noqa: E402


def _zero_charge_writes():
    found = set()
    for task in study_tasks("airline"):
        eff = effective_gold_writes("airline", task)
        init = task.initial_state
        env = t.fresh_environment("airline")
        env.set_state(initialization_data=init.initialization_data if init else None,
                      initialization_actions=init.initialization_actions if init else None,
                      message_history=[])
        db, k = env.tools.db, 0
        for i, a in enumerate(task.evaluation_criteria.actions or []):
            is_eff = k < len(eff) and (a.name, a.arguments) == (eff[k]["name"],
                                                                eff[k]["arguments"])
            pid, rid = a.arguments.get("payment_id"), a.arguments.get("reservation_id")
            res = db.reservations.get(rid) if rid else None
            before = None
            if is_eff and pid and res is not None:
                pm = db.users[res.user_id].payment_methods[pid]
                before = (len(res.payment_history), getattr(pm, "amount", None))
            env.get_response(ToolCall(id=f"g{i}", name=a.name, arguments=a.arguments,
                                      requestor=a.requestor))
            if before is not None:
                pm = db.users[res.user_id].payment_methods[pid]
                if (len(res.payment_history), getattr(pm, "amount", None)) == before:
                    found.add(("airline", str(task.id), k, a.name))
            k += is_eff
        assert k == len(eff), f"airline {task.id}: effective gold not walked in order"
    return found


def test_zero_charge_list_is_every_payment_write_that_records_no_payment():
    found = _zero_charge_writes()
    assert {(d, t_, k) for d, t_, k, _ in found} == set(ls.ZERO_CHARGE)
    assert {name for *_, name in found} == {ls.ZERO_CHARGE_TOOL}
