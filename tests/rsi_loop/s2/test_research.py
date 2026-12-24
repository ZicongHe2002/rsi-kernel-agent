import pytest
from rsi_kernel_agent.loop.research import Hypothesis, PredictionLedger, make_questions, derive_method


def test_questions_capture_competing_explanations():
    evidence = {'candidate_exhausted': True, 'predictions_wrong': True, 'compilation_target_missing': True}
    rows = make_questions(evidence, history=[])
    assert len(rows) >= 3
    assert all(row['known_facts'] and row['minimal_experiment'] and row['budget'] > 0 for row in rows)


def test_hypothesis_predictions_are_frozen_before_results():
    h = Hypothesis(id='h1', claim='full path dominates', alternatives=['mask path'], applicability={'family': 'flex'},
                   prediction_per_case={'T1': 'pass'}, expected_ir={'region': 'main'},
                   falsifier='T1 fails', cost={'events': 20}, evidence_refs=[])
    ledger = PredictionLedger()
    ledger.freeze('plan:a', [h])
    with pytest.raises(ValueError, match='frozen'):
        ledger.freeze('plan:a', [h])
    result = ledger.record_result('T1', {'observed': 'fail'})
    assert result['status'] == 'recorded'
    assert ledger.predictions['T1']['h1']['prediction'] == 'pass'


def test_new_mechanism_is_structured_and_not_named_by_tile_only():
    result = derive_method('Q = (QK)V with explicit state merge', existing={'base2', 'panel'})
    assert result['status'] == 'agent_discovered'
    assert result['spec']['formula']
    assert 'state_invariant' in result['spec']
    tile = derive_method('tile=128', existing={'base2', 'panel'})
    assert tile['status'] != 'agent_discovered'
