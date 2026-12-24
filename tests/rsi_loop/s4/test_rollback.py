from rsi_kernel_agent.loop.policy import PolicyRegistry, PolicyPatch


def test_rollback_is_atomic_for_policy_and_memory_snapshot():
    trusted = {}
    registry = PolicyRegistry(receipt_lookup=trusted.get, initial_id='R0', initial_policy={'mode': 'legacy'}, initial_memory='M0')
    p = PolicyPatch('p1', 'R0', 'search', {'mode': 'legacy'}, {'mode': 'probe'}, ['e'], 'metric', 'counter', ['search'], 'R0', 'agent')
    trial = registry.materialize_isolated(p, memory='M1')
    trusted["rcpt:1"] = {'status': 'passed', 'evidence_kind': 'live', 'evaluator_receipt': {'schema_version': 'rsi.evaluator-receipt.v1', 'receipt_id': 'rcpt:1', 'evaluator_id': 'independent-evaluator', 'parent': 'R0', 'trial': trial['version_id'], 'protocol_digest': 'p', 'raw_stats_digest': 's', 'decision': 'promote', 'sealed': True}}
    registry.promote(trial["version_id"], parent="R0", evidence=trusted["rcpt:1"])
    assert registry.current()['memory'] == 'M1'
    assert registry.rollback('R0')['memory'] == 'M0'

