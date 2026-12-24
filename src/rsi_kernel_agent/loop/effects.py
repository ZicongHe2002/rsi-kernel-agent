"""Versioned method effect records and replay-safe memory projection."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any, Mapping

@dataclass(frozen=True)
class MethodEffectV2:
    effect_id: str
    method_ids: list[str]
    scope: str
    workload_digest: str
    previous_context: dict[str, Any]
    control_run_refs: list[str]
    trial_run_refs: list[str]
    pairs: list[dict[str, Any]]
    raw_stats_digest: str
    protocol_version: str
    delta: dict[str, float]
    status: str
    provenance: str
    schema_version: str = 'rsi.effect.v2'

    def to_dict(self):
        return asdict(self)


def validate_effect(row: Mapping[str, Any]) -> dict[str, Any]:
    if row.get('schema_version') == 1:
        return {'status': 'legacy'}
    required = {'effect_id', 'method_ids', 'scope', 'workload_digest', 'pairs', 'status', 'provenance',
                'raw_stats_digest', 'protocol_version', 'delta'}
    missing = sorted(required - set(row))
    if missing:
        return {'status': 'rejected', 'reason': 'missing_fields', 'fields': missing}
    if row.get('schema_version') != 'rsi.effect.v2':
        return {'status': 'rejected', 'reason': 'schema_version'}
    if row.get('scope') not in {'main_kernel', 'public_call', 'full_call'}:
        return {'status': 'rejected', 'reason': 'scope'}
    if not isinstance(row.get('raw_stats_digest'), str) or not row['raw_stats_digest'].strip():
        return {'status': 'rejected', 'reason': 'raw_stats_digest'}
    if not isinstance(row.get('protocol_version'), str) or not row['protocol_version'].strip():
        return {'status': 'rejected', 'reason': 'protocol_version'}
    if not isinstance(row.get('method_ids'), list) or not row['method_ids']:
        return {'status': 'rejected', 'reason': 'method_ids'}
    if not row.get('pairs') or any(not {'layout', 'direction', 'control', 'trial'} <= set(pair) for pair in row['pairs']):
        return {'status': 'rejected', 'reason': 'explicit_pairs'}
    pair_ids = {(pair['layout'], pair['direction']) for pair in row['pairs']}
    if len(pair_ids) != len(row['pairs']):
        return {'status': 'rejected', 'reason': 'duplicate_pair'}
    if any(pair['control'] == pair['trial'] for pair in row['pairs']):
        return {'status': 'rejected', 'reason': 'same_run_pair'}
    if row.get('control_run_refs') and any(pair['control'] not in row['control_run_refs'] for pair in row['pairs']):
        return {'status': 'rejected', 'reason': 'control_pair_mismatch'}
    if row.get('trial_run_refs') and any(pair['trial'] not in row['trial_run_refs'] for pair in row['pairs']):
        return {'status': 'rejected', 'reason': 'trial_pair_mismatch'}
    if not isinstance(row.get('delta'), Mapping) or not {'control', 'trial'} <= set(row['delta']):
        return {'status': 'rejected', 'reason': 'delta'}
    return {'status': 'passed'}


def effect_delta(row: Mapping[str, Any]) -> float:
    delta = row.get('delta', {})
    old, new = float(delta.get('control', 0)), float(delta.get('trial', 0))
    if old == 0:
        raise ValueError('zero control')
    return round((1 - new / old) * 100, 2)
