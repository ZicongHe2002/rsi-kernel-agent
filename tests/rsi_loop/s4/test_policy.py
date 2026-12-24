import pytest
from rsi_kernel_agent.loop.policy import PolicyPatch, PolicyRegistry, validate_policy_patch


def patch(**kwargs):
    data = dict(patch_id='patch:1', parent_digest='R0', target='candidate_sort', before={'mode': 'single'},
                after={'mode': 'discriminating_probe'}, trigger_refs=['q1'], expected_metric='covered_pairs',
                counterexample='same labels', allowed_paths=['policy/search'], rollback_ref='R0', author_kind='agent')
    data.update(kwargs)
    return PolicyPatch(**data)


def receipt(parent, trial):
    return {
        'status': 'passed', 'evidence_kind': 'live',
        'evaluator_receipt': {
            'schema_version': 'rsi.evaluator-receipt.v1', 'receipt_id': 'rcpt:1',
            'evaluator_id': 'independent-evaluator', 'parent': parent, 'trial': trial,
            'protocol_digest': 'protocol:1', 'raw_stats_digest': 'stats:1',
            'decision': 'promote', 'sealed': True,
        },
    }


def test_policy_patch_rejects_budget_evaluator_and_hardcoded_changes():
    assert validate_policy_patch(patch())['status'] == 'passed'
    for bad in [patch(target='evaluator'), patch(target='budget'),
                patch(after={'task_id': 'job-1451'}), patch(before={'comment': 'only'})]:
        assert validate_policy_patch(bad)['status'] == 'rejected'


def test_registry_promotes_only_from_current_parent_and_rolls_back():
    trusted = {}
    registry = PolicyRegistry(initial_id="R0", initial_policy={"mode":"legacy"}, receipt_lookup=trusted.get)
    trial = registry.materialize_isolated(patch())
    trusted["rcpt:1"] = receipt("R0", trial["version_id"])
    assert trial['status'] == 'passed'
    promoted = registry.promote(trial['version_id'], parent='R0', evidence=receipt('R0', trial['version_id']))
    assert promoted['status'] == 'promoted'
    assert registry.current()['id'] == trial['version_id']
    assert registry.rollback('R0')['status'] == 'rolled_back'
    assert registry.current()['id'] == 'R0'
    assert registry.promote(trial['version_id'], parent='R0', evidence=receipt('R0', trial['version_id']))['status'] == 'stale_trial'


def test_registry_rejects_concurrent_parent_change():
    registry = PolicyRegistry(initial_id='R0', initial_policy={'mode': 'legacy'})
    trial = registry.materialize_isolated(patch())
    registry.force_current_for_test('R_other')
    assert registry.promote(trial['version_id'], parent='R0', evidence=receipt('R0', trial['version_id']))['status'] == 'parent_conflict'


def test_diagnosis_requires_evidence_and_preserves_rejection():
    registry = PolicyRegistry(initial_id='R0', initial_policy={'mode': 'legacy'})
    result = registry.epoch([], expected_metric='covered_pairs')
    assert result['status'] == 'retain'
    result = registry.epoch([{'id': 'f1', 'kind': 'prediction_error', 'refs': ['e1']}], expected_metric='covered_pairs')
    assert result['status'] == 'trial'



def test_untrusted_receipt_and_unaccepted_rollback_never_activate_trial():
    registry = PolicyRegistry(initial_id="R0", initial_policy={"mode":"legacy"})
    trial = registry.materialize_isolated(patch())["version_id"]
    assert registry.rollback(trial)["status"] == "unaccepted_version"
    assert registry.promote(trial, parent="R0", evidence=receipt("R0",trial))["status"] == "retain"
    assert registry.current()["id"] == "R0"
    registry.snapshot()["versions"]["R0"]["policy"]["mode"]="bad"
    assert registry.current()["policy"]["mode"]=="legacy"


def test_repeated_epoch_does_not_reissue_a_locked_version():
    registry=PolicyRegistry(initial_id="R0",initial_policy={"mode":"legacy"})
    t=registry.materialize_isolated(patch())["version_id"]
    registry.promote(t, parent="R0", evidence={})
    assert registry.materialize_isolated(patch())["status"]=="duplicate"
    assert registry.snapshot()["versions"][t]["status"]=="rejected"


def test_epoch_ignores_unclassified_facts_and_binds_actionable_evidence():
    registry = PolicyRegistry(initial_id="R0", initial_policy={"mode": "legacy"})
    ignored = registry.epoch([{"id": "note-1", "kind": "comment", "refs": ["note"]}], expected_metric="covered_pairs")
    assert ignored["status"] == "retain"
    assert ignored["reason"] == "unsupported_evidence"
    result = registry.epoch([{"id": "failure-1", "kind": "repeated_failure", "refs": ["effect:1644:T3"]}], expected_metric="covered_pairs")
    assert result["status"] == "trial"
    trial = registry.snapshot()["versions"][result["version_id"]]
    assert trial["patch"]["target"] == "retry"
    assert trial["patch"]["trigger_refs"] == ["failure-1", "effect:1644:T3"]
    assert trial["patch"]["after"]["mode"] == "bounded_retry_with_parent_change"


def test_epoch_is_idempotent_for_same_fact_batch():
    facts = [{"id": "prediction-1", "kind": "prediction_error", "refs": ["effect:1644:M00"]}]
    registry = PolicyRegistry(initial_id="R0", initial_policy={"mode": "legacy"})
    first = registry.epoch(facts, expected_metric="covered_pairs")
    second = registry.epoch(facts, expected_metric="covered_pairs")
    assert first["status"] == "trial"
    assert second["status"] == "retain"
    assert second["reason"] == "duplicate"
