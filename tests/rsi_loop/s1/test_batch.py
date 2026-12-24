from rsi_kernel_agent.loop.batch import BatchLedger


def test_batch_ledger_is_idempotent_and_parent_pinned():
    ledger = BatchLedger(parent_id='P', budget=2)
    assert ledger.reserve('c1', 'k1')['status'] == 'reserved'
    assert ledger.reserve('c1', 'k1')['status'] == 'duplicate'
    assert ledger.commit('c1', 'job1')['status'] == 'committed'
    assert ledger.commit('c1', 'job1')['status'] == 'duplicate'
    assert ledger.reserve('c2', 'k2')['status'] == 'reserved'
    assert ledger.reserve('c3', 'k3')['status'] == 'budget_exhausted'
    assert ledger.apply_parent('Q')['status'] == 'parent_conflict'


def test_unknown_submission_is_not_retried():
    ledger = BatchLedger(parent_id='P', budget=2)
    ledger.reserve('c1', 'k1')
    ledger.mark_unknown('c1', 'network')
    assert ledger.resume('c1')['status'] == 'submission_unknown'
