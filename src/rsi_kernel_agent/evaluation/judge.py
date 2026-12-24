"""Independent judge for fixture and live score tables."""
from __future__ import annotations
from typing import Any, Mapping
from .pilot import paired_score, bootstrap_ci, continual_check

def judge(results: Mapping[str, Any]) -> dict[str, Any]:
    if results.get('budget_violation') or results.get('leakage') or results.get('correctness_failures'):
        return {'decision': 'retain', 'status': 'rejected', 'reason': 'hard_gate'}
    parent, candidate = results.get('parent', []), results.get('candidate', [])
    try:
        score = paired_score(parent, candidate)
    except (TypeError, ValueError) as exc:
        return {'decision': 'retain', 'status': 'rejected', 'reason': 'invalid_pairs', 'detail': str(exc)}
    ratio_ci = bootstrap_ci([p / c for p, c in zip(parent, candidate)])
    retention = continual_check(results.get('generations', []))
    if retention['status'] != 'passed':
        return {'decision': 'retain', 'score': score, 'ratio_ci': ratio_ci, 'retention': retention, 'reason': 'forgetting'}
    if len(results.get('generations', [])) < 2:
        return {'decision': 'retain', 'score': score, 'ratio_ci': ratio_ci, 'retention': retention,
                'reason': 'insufficient_independent_generations'}
    decision = 'promote' if score['speedup'] >= 1.02 and ratio_ci[0] > 1.0 else 'retain'
    return {'decision': decision, 'score': score, 'ratio_ci': ratio_ci, 'retention': retention,
            'reason': 'threshold_met' if decision == 'promote' else 'threshold_or_ci'}
