import json
import pytest
from rsi_kernel_agent.evaluation.pilot import BudgetLedger


def test_partial_and_full_refunds_survive_restart(tmp_path):
    path = tmp_path / "account.json"
    ledger = BudgetLedger({"events": 40})
    ledger.reserve("events", 20, reservation_id="partial")
    ledger.reserve("events", 20)
    ledger.refund("events", 13, reservation_id="partial")
    ledger.refund("events", 20, reservation_id="events:1")
    ledger.save(path)
    restored = BudgetLedger.load(path, limits={"events": 40})
    assert restored.used == {"events": 7}
    assert restored.reserved == ledger.reserved
    assert restored.reserve("events", 20, reservation_id="partial")["status"] == "duplicate"
    assert restored.reserve("events", 7, reservation_id="partial")["status"] == "rejected"
    assert restored.reserve("events", 20)["reservation_id"] == "events:2"
    restored.save(path)
    with pytest.raises(ValueError, match="conflict"):
        ledger.save(path)
    with pytest.raises(ValueError):
        BudgetLedger.load(path, limits={"events": 41})
    raw = json.loads(path.read_bytes())
    raw["used"]["events"] = 0
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        BudgetLedger.load(path, limits={"events": 40})


def test_unrecoverable_original_amount_must_not_be_invented():
    ledger = BudgetLedger({"events": 100})
    ledger.reserve("events", 5, reservation_id="pending")
    snapshot = ledger.snapshot()
    del snapshot["reserved"][0]["original_amount"]
    with pytest.raises(ValueError):
        BudgetLedger.from_snapshot(snapshot, limits={"events": 100})


def test_auto_id_never_reuses_an_explicit_reservation():
    ledger = BudgetLedger({"events": 2})
    ledger.reserve("events", 1, reservation_id="events:1")
    assert ledger.reserve("events", 1)["status"] == "reserved"
    assert ledger.used["events"] == 2
