"""LLO evidence binding with static and dynamic metrics kept separate."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any, Mapping

@dataclass(frozen=True)
class TargetLLO:
    region: str
    expected: dict[str, Any]
    invariants: dict[str, Any]
    max_resources: dict[str, Any]
    falsifier: str
    schema_version: str = 'rsi.target-llo.v1'


def bind_llo_metrics(target: TargetLLO, listing: Mapping[str, Any]) -> dict[str, Any]:
    if listing.get('module_id') != target.region or listing.get('region') != target.region:
        return {'status': 'rejected', 'reason': 'wrong_module_or_region'}
    metrics = {}
    for key, value in listing.get('metrics', {}).items():
        metrics[key] = {'value': value, 'scope': 'static', 'unit': 'count'}
    dynamic = listing.get('dynamic', {}) if listing.get('dynamic_grid') else {}
    metrics['cycles'] = ({'value': dynamic.get('cycles'), 'scope': 'dynamic', 'unit': 'cycles'} if 'cycles' in dynamic else None)
    missing = {}
    if not listing.get('dynamic_grid') or 'cycles' not in dynamic:
        missing['cycles'] = 'dynamic grid or cycle sample unavailable'
    return {'status': 'passed', 'target': asdict(target), 'metrics': metrics,
            'missing_reason': missing, 'target_state': 'reached' if all(
                key in listing.get('metrics', {}) and listing['metrics'][key] == value
                for key, value in target.expected.items()) else 'unknown'}

