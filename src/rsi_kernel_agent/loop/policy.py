"""Declarative research policy patches with atomic versioning."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass, asdict
import hashlib
from .checkpoint import commit_json
from typing import Any, Iterable, Mapping
import json
from pathlib import Path
from ..contracts import canonical_json

_ALLOWED_TARGETS = {'search', 'candidate_sort', 'retry', 'experiment_design', 'memory_retrieval', 'workflow_order'}
_FORBIDDEN_WORDS = {'evaluator', 'budget', 'test_set', 'hidden', 'credential', 'network', 'tolerance', 'validator'}

@dataclass(frozen=True)
class PolicyPatch:
    patch_id: str
    parent_digest: str
    target: str
    before: dict[str, Any]
    after: dict[str, Any]
    trigger_refs: list[str]
    expected_metric: str
    counterexample: str
    allowed_paths: list[str]
    rollback_ref: str
    author_kind: str

    def to_dict(self):
        return asdict(self)


def validate_policy_patch(patch: PolicyPatch | Mapping[str, Any]) -> dict[str, Any]:
    row = patch.to_dict() if isinstance(patch, PolicyPatch) else dict(patch)
    if row.get('target') not in _ALLOWED_TARGETS:
        return {'status': 'rejected', 'reason': 'protected_target'}
    if not row.get('trigger_refs') or not row.get('allowed_paths'):
        return {'status': 'rejected', 'reason': 'missing_evidence'}
    if row.get('before') == row.get('after') or set(row.get('before', {})) <= {'comment'} or set(row.get('after', {})) <= {'comment'}:
        return {'status': 'rejected', 'reason': 'no_behavior_change'}
    encoded = canonical_json(row).casefold()
    for word in _FORBIDDEN_WORDS:
        if word in encoded:
            return {'status': 'rejected', 'reason': 'protected_contract', 'token': word}
    if any('job-' in canonical_json(value).casefold() or 'task_id' in canonical_json(value) for value in (row.get('before', {}), row.get('after', {}))):
        return {'status': 'rejected', 'reason': 'hardcoded_task'}
    return {'status': 'passed'}


class PolicyRegistry:
    def __init__(self, *, initial_id: str, initial_policy: Mapping[str, Any], initial_memory: str = 'M0', receipt_lookup=None, initial_bindings=None):
        self._receipt_lookup = receipt_lookup
        self.versions = {initial_id: {'id': initial_id, 'parent': None, 'policy': dict(initial_policy),
                                     'memory': initial_memory, 'status': 'active'}}
        self.versions[initial_id]["bindings"] = _bindings(initial_bindings or {})
        self._revision = None
        self._current = initial_id
        self.rejections = []

    def current(self):
        return deepcopy(self.versions[self._current])

    def materialize_isolated(self, patch: PolicyPatch, *, memory: str | None = None, bindings=None) -> dict[str, Any]:
        verdict = validate_policy_patch(patch)
        if verdict['status'] != 'passed':
            self.rejections.append({'patch': patch.to_dict(), 'reason': verdict})
            return {'status': 'rejected', **verdict}
        parent = self.versions.get(self._current)
        parent_digest = patch.parent_digest
        if patch.rollback_ref != parent_digest or not parent or parent['id'] != parent_digest:
            return {'status': 'parent_conflict', 'current': self._current}
        refs = _bindings(parent["bindings"] if bindings is None else bindings)
        version_id = _trial_id(patch.to_dict(), memory or parent["memory"], refs)
        if version_id in self.versions:
            return {'status': 'duplicate', 'version_id': version_id}
        policy = deepcopy(parent['policy']); policy[patch.target] = deepcopy(patch.after)
        self.versions[version_id] = {"bindings": refs, 'id': version_id, 'parent': parent_digest, 'policy': policy,
                                     'memory': memory or parent['memory'], 'patch': patch.to_dict(), 'status': 'trial'}
        return {'status': 'passed', 'version_id': version_id, 'version': deepcopy(self.versions[version_id])}

    def promote(self, version_id: str, *, parent: str, evidence: Mapping[str, Any]) -> dict[str, Any]:
        """Activate a trial only from a sealed independent evaluator receipt.

        A status string or a fixture label is deliberately insufficient. The
        receipt must bind the exact parent, trial, protocol and raw statistics.
        """
        if self._current != parent:
            return {'status': 'parent_conflict', 'current': self._current}
        version = self.versions.get(version_id)
        if not version or version.get('parent') != parent or version.get('promoted_once') or version['status'] != 'trial':
            return {'status': 'stale_trial'}
        evidence = deepcopy(dict(evidence))
        verdict = validate_evaluator_receipt(evidence, parent=parent, trial=version_id)
        if verdict["status"] == "passed":
            receipt_id = evidence["evaluator_receipt"]["receipt_id"]
            trusted = self._receipt_lookup(receipt_id) if self._receipt_lookup else None
            if trusted != evidence or evidence.get("evidence_kind") != "live":
                verdict = {"status": "rejected", "reason": "untrusted_evaluator_receipt"}
            elif any(v.get("promotion_receipt", {}).get("receipt_id") == receipt_id for v in self.versions.values()):
                verdict = {"status": "rejected", "reason": "replayed_evaluator_receipt"}
        if verdict['status'] != 'passed':
            version['status'] = 'rejected'
            self.rejections.append({'version_id': version_id, 'evidence': dict(evidence), 'verdict': verdict})
            return {'status': 'retain', 'reason': verdict['reason']}
        self.versions[parent]['status'] = 'superseded'
        version['status'] = 'active'
        version['promoted_once'] = True
        version['promotion_receipt'] = dict(evidence['evaluator_receipt'])
        self._current = version_id
        return {'status': 'promoted', 'version_id': version_id}

    def rollback(self, version_id: str) -> dict[str, Any]:
        if version_id not in self.versions:
            return {'status': 'unknown_version'}
        target = self.versions[version_id]
        if target["parent"] is not None and not target.get("promoted_once"):
            return {"status": "unaccepted_version"}
        self.versions[self._current]["status"] = "superseded"
        self._current = version_id
        target["status"] = "active"
        return {**self.current(), 'status': 'rolled_back'}

    def force_current_for_test(self, version_id: str):
        self._current = version_id

    def epoch(self, facts: Iterable[Mapping[str, Any]], *, expected_metric: str) -> dict[str, Any]:
        rules = {
            "prediction_error": ("experiment_design", "discriminating_probe", "The observed difference may reflect measurement noise"),
            "repeated_failure": ("retry", "bounded_retry_with_parent_change", "A new parent may reproduce the same failure"),
            "retrieval_no_increment": ("search", "stop_on_no_new_evidence", "A revised query could still find new evidence"),
            "candidate_exhausted": ("candidate_sort", "prioritize_uncovered_candidates", "Untried mechanisms may be infeasible"),
            "invalid_validation": ("workflow_order", "validate_before_measure", "Failure could be infrastructure related"),
            "performance_reversal": ("experiment_design", "add_reversal_probe", "Different programs may explain the reversal"),
        }
        facts = list(facts)
        groups = {}
        for fact in facts:
            if not isinstance(fact, Mapping):
                continue
            kind, identity, refs = fact.get("kind"), fact.get("id"), fact.get("refs")
            if (not isinstance(kind, str) or kind not in rules or not isinstance(refs, list) or not refs
                    or any(not isinstance(v, str) or not v.strip() for v in [identity, *refs])):
                continue
            groups.setdefault(kind, {}).setdefault(identity, set()).update(refs)
        if not groups:
            reason = "unsupported_evidence" if facts else "insufficient_evidence"
            return dict(status="retain", reason=reason, current=self._current)
        kind = min(groups, key=lambda k: (-len(groups[k]), k))
        target, mode, alternative = rules[kind]
        triggers = list(dict.fromkeys(ref for key, refs in sorted(groups[kind].items()) for ref in [key, *sorted(refs)]))
        before = self.current()["policy"].get(target, {"mode": "legacy"})
        if before.get("mode") == mode:
            return dict(status="retain", reason="no_behavior_change", current=self._current)
        key = canonical_json([self._current, kind, triggers, expected_metric])
        patch = PolicyPatch(
            patch_id="patch:auto-" + hashlib.sha256(key.encode()).hexdigest()[:16],
            parent_digest=self._current, target=target, before=before, after={**before, "mode": mode},
            trigger_refs=triggers, expected_metric=expected_metric, counterexample=alternative,
            allowed_paths=["policy/" + target], rollback_ref=self._current, author_kind="rule_based")
        trial = self.materialize_isolated(patch)
        if trial["status"] != "passed":
            return dict(status="retain", reason=trial.get("reason", trial["status"]), current=self._current)
        return dict(status="trial", version_id=trial["version_id"], current=self._current,
                    reason="independent_evaluator_receipt_required", trigger_refs=triggers, fact_kind=kind)

    def snapshot(self) -> dict[str, Any]:
        return deepcopy({'current': self._current, 'versions': self.versions, 'rejections': self.rejections})

    @classmethod
    def load(cls, path: str | Path, *, receipt_lookup=None):
        raw = Path(path).read_bytes()
        data = json.loads(raw)
        if data.get("schema") != "rsi.policy-registry.v1":
            raise ValueError("unsupported registry schema")
        versions, current = data["versions"], data["current"]
        roots = [key for key, row in versions.items() if row["parent"] is None]
        if len(roots) != 1 or [k for k, v in versions.items() if v["status"] == "active"] != [current]:
            raise ValueError("invalid registry pointers")
        root = versions[roots[0]]
        reg = cls(initial_id=roots[0], initial_policy=root["policy"], initial_memory=root["memory"],
                  initial_bindings=root["bindings"], receipt_lookup=receipt_lookup)
        accepted = {roots[0]}
        receipts = set()
        for key, row in versions.items():
            if key != row["id"] or not row["memory"]:
                raise ValueError("invalid version identity")
            if key == roots[0]:
                if row["status"] not in ("active", "superseded") or row.get("promotion_receipt"):
                    raise ValueError("invalid registry root")
                continue
            parent = row["parent"]
            patch = PolicyPatch(**row["patch"])
            if (parent not in versions or patch.parent_digest != parent or patch.rollback_ref != parent
                    or validate_policy_patch(patch)["status"] != "passed"
                    or key != _trial_id(patch.to_dict(), row["memory"], _bindings(row["bindings"]))
                    or row["policy"] != {**versions[parent]["policy"], patch.target: patch.after}):
                raise ValueError("invalid policy lineage")
            if row["status"] in ("trial", "rejected"):
                if row.get("promoted_once") or row.get("promotion_receipt"):
                    raise ValueError("unaccepted policy has a receipt")
                continue
            receipt = row.get("promotion_receipt", {})
            rid = receipt.get("receipt_id")
            evidence = dict(status="passed", evidence_kind="live", evaluator_receipt=receipt)
            if (row["status"] not in ("active", "superseded") or row.get("promoted_once") is not True
                    or validate_evaluator_receipt(evidence, parent=parent, trial=key)["status"] != "passed"
                    or rid in receipts or receipt_lookup is None or receipt_lookup(rid) != evidence):
                raise ValueError("unverified promotion receipt")
            receipts.add(rid)
            accepted.add(key)
        for row in versions.values():
            seen = set()
            ancestor = row["parent"]
            while ancestor is not None:
                if ancestor in seen or ancestor not in accepted:
                    raise ValueError("invalid ancestor")
                seen.add(ancestor)
                ancestor = versions[ancestor]["parent"]
        reg.versions, reg._current, reg.rejections = versions, current, data["rejections"]
        reg._revision = hashlib.sha256(raw).digest()
        return reg

    def save(self, path: str | Path) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = {"schema": "rsi.policy-registry.v1", **self.snapshot()}
        self._revision = commit_json(dest, data, self._revision, label="registry")


def _bindings(refs):
    if not isinstance(refs, dict) or (refs and set(refs) != {"index", "templates", "cache_namespace"}):
        raise ValueError("invalid policy bindings")
    if any(not isinstance(v, str) or not v.strip() for v in refs.values()):
        raise ValueError("empty policy binding")
    return dict(refs)


def _trial_id(patch, memory, bindings):
    payload = dict(parent=patch["parent_digest"], patch=patch, memory=memory, bindings=bindings)
    return "R" + hashlib.sha256(canonical_json(payload).encode()).hexdigest()[:12]


def validate_evaluator_receipt(evidence: Mapping[str, Any], *, parent: str, trial: str) -> dict[str, Any]:
    receipt = evidence.get('evaluator_receipt')
    if evidence.get('status') != 'passed' or not isinstance(receipt, Mapping):
        return {'status': 'rejected', 'reason': 'missing_sealed_evaluator_receipt'}
    required = ('schema_version', 'receipt_id', 'evaluator_id', 'parent', 'trial',
                'protocol_digest', 'raw_stats_digest', 'decision', 'sealed')
    missing = [key for key in required if key not in receipt]
    if missing:
        return {'status': 'rejected', 'reason': 'receipt_missing:' + ','.join(missing)}
    if receipt.get('schema_version') != 'rsi.evaluator-receipt.v1':
        return {'status': 'rejected', 'reason': 'receipt_schema'}
    if receipt.get('parent') != parent or receipt.get('trial') != trial:
        return {'status': 'rejected', 'reason': 'receipt_binding'}
    if receipt.get('decision') != 'promote' or receipt.get('sealed') is not True:
        return {'status': 'rejected', 'reason': 'receipt_decision_not_sealed'}
    if not all(isinstance(receipt.get(key), str) and receipt.get(key).strip() for key in
               ('receipt_id', 'evaluator_id', 'protocol_digest', 'raw_stats_digest')):
        return {'status': 'rejected', 'reason': 'receipt_identity'}
    if evidence.get('evidence_kind') in {'fixture', 'synthetic'} or receipt.get('evaluator_id') in {'fixture', 'agent', 'self'}:
        return {'status': 'rejected', 'reason': 'synthetic_evaluator'}
    return {'status': 'passed'}




