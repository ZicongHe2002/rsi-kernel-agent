"""Append-only, compatibility-aware memory projection helpers."""
from __future__ import annotations
from copy import deepcopy
from .effects import validate_effect

class MemoryProjection:
    def __init__(self):
        self.rows = {}
    def import_record(self, row):
        verdict = validate_effect(row)
        if verdict['status'] == 'rejected':
            return verdict
        key = row.get('effect_id') or f"legacy:{row.get('method_id')}"
        if key in self.rows and self.rows[key] != row:
            return {"status": "rejected", "reason": "identity_conflict"}
        if key in self.rows:
            return {'status': 'duplicate', 'effect_id': key}
        self.rows[key] = deepcopy(row)
        return {'status': 'legacy' if verdict['status'] == 'legacy' else 'imported', 'effect_id': key}


def retrieve_before(rows, *, cutoff: int, workload: str, scope: str):
    matches = [row for row in rows if type(row.get('created')) is int and row['created'] < cutoff and row.get('workload') == workload and row.get('scope') == scope]
    matches.sort(key=lambda row: row.get('created', 0))
    counterexamples = [row for row in matches if row.get("status") in {"contradicted", "refuted"}
                       or row.get("prediction_status") == "contradicted"]
    return deepcopy(dict(matches=matches, counterexamples=counterexamples))
