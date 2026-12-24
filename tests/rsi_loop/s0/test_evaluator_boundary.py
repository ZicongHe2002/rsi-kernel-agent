import pytest
from rsi_kernel_agent.loop.evaluator import IndependentEvaluator, ProtectedBoundaryError


def test_evaluator_owns_reference_and_rejects_agent_paths(tmp_path):
    reference = tmp_path / 'reference.json'
    reference.write_text('{"answer": 1}')
    evaluator = IndependentEvaluator(reference_root=tmp_path, protected_paths={reference})
    assert evaluator.check_candidate_changes({'src/new.py': 'x'})['status'] == 'passed'
    with pytest.raises(ProtectedBoundaryError):
        evaluator.check_candidate_changes({'reference.json': 'tamper'})


def test_evaluator_rejects_forced_promotion_and_scope_mixing():
    evaluator = IndependentEvaluator(reference_root='.', protected_paths=set())
    with pytest.raises(ValueError, match='promotion'):
        evaluator.compare({'promotion': True}, {'promotion': False})
    with pytest.raises(ValueError, match='scope'):
        evaluator.compare({'scope': 'main_kernel', 'latency': 1}, {'scope': 'host', 'latency': 0.1})


def test_evaluator_accepts_only_paired_complete_runs():
    evaluator = IndependentEvaluator(reference_root='.', protected_paths=set())
    result = evaluator.compare(
        {'scope': 'main_kernel', 'latency': 10, 'correctness': 'passed', 'run_id': 'p'},
        {'scope': 'main_kernel', 'latency': 9, 'correctness': 'passed', 'run_id': 'c'},
    )
    assert result['status'] == 'passed'
    assert result['latency_reduction'] == pytest.approx(.1)
