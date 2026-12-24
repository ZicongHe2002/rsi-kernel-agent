from copy import deepcopy
from rsi_kernel_agent.evaluation.pilot import BudgetLedger, check_leakage, continual_check


def test_e01_refused_refund_cannot_release_capacity():
    ledger = BudgetLedger({"events": 16640})
    ledger.reserve("events", 16620, reservation_id="completed")
    ledger.reserve("events", 20, reservation_id="reserved")
    before = deepcopy(ledger.reserved)
    assert ledger.refund("events", 21, reservation_id="reserved")["status"] == "rejected"
    assert ledger.reserved == before
    assert ledger.reserve("events", 1)["status"] == "rejected"
    assert ledger.refund("events", 16641)["status"] == "rejected"
    assert ledger.used["events"] == 16640


def test_e02_idempotent_reservation_never_changes_original_amount():
    ledger = BudgetLedger({"events": 80})
    ledger.reserve("events", 20, reservation_id="window")
    assert ledger.reserve("events", 21, reservation_id="window")["status"] == "rejected"
    assert ledger.refund("events", 13, reservation_id="window")["status"] == "refunded"
    assert ledger.reserve("events", 20, reservation_id="window")["status"] == "duplicate"
    assert ledger.used["events"] == 7


def test_e03_renamed_hidden_inputs_require_independent_signatures():
    assert check_leakage([dict(group="selection", task="renamed")])["status"] == "rejected"
    rows = [dict(task="a", signature="layout", group="training"),
            dict(task="b", signature="layout", group="holdout")]
    assert check_leakage(rows)["status"] == "rejected"


def test_e08_exclude_contaminated_evidence():
    for field in ("revealed", "handwritten_as_autonomous", "future_run", "shared_cache"):
        row = {"group":"test", "signature":"layout", field: True}
        assert check_leakage([row])["status"] == "rejected"


def test_e09_invalid_generation_does_not_count_as_retention():
    for row in ({}, {"old_score": 1, "new_score": float("nan")}, {"old_score": 0, "new_score": 1}):
        assert continual_check([row])["status"] == "rejected"
