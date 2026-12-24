"""Candidate identity, cost projection and batch admission for S1."""
from __future__ import annotations

from dataclasses import dataclass, field
import ast
import hashlib
import json
from typing import Any, Iterable, Mapping

from ..contracts import canonical_json


def _hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _normalise_source(source: str) -> str:
    try:
        tree = ast.parse(source)
        return ast.dump(tree, annotate_fields=True, include_attributes=False)
    except SyntaxError:
        return " ".join(line.split("#", 1)[0].strip() for line in source.splitlines())


def candidate_keys(*, parent: Mapping[str, Any], contract: Mapping[str, Any], config: Mapping[str, Any],
                   methods: Iterable[str], device: str, compilation_env: Mapping[str, Any],
                   protocol: Mapping[str, Any], source: str, static_branches: Mapping[str, Any],
                   executable_id: str | None = None, runtime_ms: float | None = None,
                   job_id: str | None = None) -> dict[str, str]:
    context = {
        "parent": parent, "contract": contract, "config": config,
        "methods": list(methods), "device": device, "compilation_env": compilation_env,
        "protocol": protocol,
    }
    realization = {"context": context, "source": _normalise_source(source),
                   "static_branches": static_branches, "executable_id": executable_id}
    return {"context_key": _hash(context), "realization_key": _hash(realization)}


def candidate_summary_from_model(result: Mapping[str, Any]) -> dict[str, Any]:
    outputs = dict(result.get("outputs", {}))
    source_extra = outputs.get("extra_dot_flops", 0)
    aligned_extra = outputs.get("aligned_extra_dot_flops", source_extra)
    useful = outputs.get("semantic_dot_flops", outputs.get("work_flops"))
    source_dot = outputs.get("algorithm_dot_flops", outputs.get("work_flops"))
    logical_bytes = outputs.get("logical_bytes", outputs.get("total_bytes"))
    if logical_bytes is None:
        byte_fields = ("cache_read_bytes", "cache_update_bytes", "replay_value_bytes", "state_bytes")
        components = {key: outputs[key] for key in byte_fields if isinstance(outputs.get(key), (int, float))}
        logical_bytes = sum(components.values()) if components else None
    else:
        components = {"explicit": logical_bytes}
    requested = outputs.get("requested_bytes", outputs.get("kv_tile_bytes"))
    predicted = outputs.get("resource_lower_bound_s")
    return {
        "useful_flops": useful,
        "source_dot_flops": source_dot,
        "source_extra_flops": source_extra,
        "padding_extra_flops": aligned_extra - source_extra,
        "aligned_extra_flops": aligned_extra,
        "alignment_includes_padding": True,
        "logical_bytes": logical_bytes,
        "logical_bytes_components": components,
        "logical_bytes_source": "explicit" if "explicit" in components else "named_components" if components else "missing",
        "requested_bytes_proxy": requested,
        "predicted_cost": predicted,
        "predicted_cost_unit": "s" if predicted is not None else None,
        "hardware_flops": None,
        "assumptions": list(result.get("assumptions", [])),
        "missing_reasons": dict(result.get("unavailable", {})),
        "model_revision": result.get("model_revision"),
    }


@dataclass(frozen=True)
class CandidateProposal:
    candidate_id: str
    method_id: str
    recipe: tuple[str, ...]
    parent_id: str
    task_id: str
    template_available: bool
    measured: bool
    status: str
    metadata: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id, "method_id": self.method_id,
            "recipe": list(self.recipe), "parent_id": self.parent_id, "task_id": self.task_id,
            "template_available": self.template_available, "measured": self.measured,
            "status": self.status, "metadata": json.loads(canonical_json(self.metadata)),
            "source": self.source, "config": json.loads(canonical_json(self.config)),
        }


def classify_attempt(proposal: CandidateProposal | Mapping[str, Any], history: Iterable[Mapping[str, Any]],
                     contract: Mapping[str, Any]) -> dict[str, Any]:
    item = proposal.to_dict() if isinstance(proposal, CandidateProposal) else dict(proposal)
    parent = contract.get("parent_id") or item.get("parent_id")
    prior = [row for row in history if row.get("candidate_id") == item.get("candidate_id")]
    if prior and all(row.get("parent_id") == parent for row in prior):
        if any(row.get("status") in {"passed", "confirmed", "measured"} for row in prior):
            return {"reason_code": "already_measured", "action": "defer"}
        return {"reason_code": "blocked_same_context", "action": "blocked"}
    if prior and any(row.get("parent_id") != parent for row in prior):
        return {"reason_code": "retry_eligible", "action": "retest", "previous_parent_ids": sorted({r.get("parent_id") for r in prior})}
    return {"reason_code": "new", "action": "eligible"}


def select_batch(proposals: Iterable[CandidateProposal | Mapping[str, Any]], *, parent: str,
                 mode: str = "batch", budget: int = 0, pinned_parent: str | None = None,
                 already_scheduled: set[str] | None = None, seen_realizations: set[str] | None = None,
                 confirmations: set[str] | None = None) -> dict[str, Any]:
    if mode not in {"legacy", "shadow", "batch"}:
        raise ValueError("unknown selection mode")
    if pinned_parent is not None and pinned_parent != parent:
        return {"status": "blocked", "reason_codes": ["parent_conflict"], "all_items": [],
                "eligible": [], "scheduled": [], "deferred": [], "implementation_queue": [], "retests": []}
    already_scheduled = already_scheduled or set()
    seen_realizations = seen_realizations or set()
    confirmations = confirmations or set()
    all_items, eligible, scheduled, deferred, implementation_queue, retests = [], [], [], [], [], []
    for raw in proposals:
        item = raw.to_dict() if isinstance(raw, CandidateProposal) else dict(raw)
        item.setdefault("reason_codes", [])
        item["reason_codes"] = list(item["reason_codes"])
        all_items.append(item)
        if item.get("parent_id") != parent:
            item["reason_codes"].append("parent_conflict")
            deferred.append(item)
            continue
        if not item.get("template_available", False):
            item["reason_codes"].append("needs_implementation")
            implementation_queue.append(item)
            continue
        realization = item.get("metadata", {}).get("realization_key")
        if realization in seen_realizations and item.get("candidate_id") not in confirmations:
            item["reason_codes"].append("compiled_equivalent")
            deferred.append(item)
            continue
        if item.get("measured") and item.get("candidate_id") not in confirmations:
            item["reason_codes"].append("already_measured")
            deferred.append(item)
            continue
        item["reason_codes"].append("eligible")
        eligible.append(item)
        if item.get("parent_id") != parent:
            continue
        if item.get("candidate_id") in already_scheduled:
            item["reason_codes"].append("already_scheduled")
            deferred.append(item)
            continue
        if len(scheduled) < max(0, budget):
            item["reason_codes"].append("scheduled")
            scheduled.append(item)
        else:
            item["reason_codes"].append("budget_deferred")
            deferred.append(item)
    for item in eligible:
        if item.get("candidate_id") in {x.get("candidate_id") for x in scheduled}:
            continue
        if item.get("candidate_id") in confirmations and item not in scheduled and len(scheduled) < max(0, budget):
            item["reason_codes"].append("confirmation")
            scheduled.append(item)
    for item in all_items:
        if "retry_eligible" in item.get("reason_codes", []):
            retests.append(item)
    return {"status": "passed", "mode": mode, "all_items": all_items, "eligible": eligible,
            "scheduled": scheduled, "deferred": deferred, "implementation_queue": implementation_queue,
            "retests": retests, "reason_codes": {item["candidate_id"]: item["reason_codes"] for item in all_items}}


def decide_promotion(confirmed_pairs: Iterable[Mapping[str, Any]], *, threshold: float, max_regression: float) -> dict[str, Any]:
    pairs = list(confirmed_pairs)
    if not pairs:
        return {"decision": "inconclusive", "reason_codes": ["no_pairs"]}
    reductions = []
    seen = set()
    for pair in pairs:
        parent, candidate = pair.get("parent", {}), pair.get("candidate", {})
        pair_id = pair.get("pair_id") or (parent.get("run_id"), candidate.get("run_id"))
        if pair_id in seen:
            return {"decision": "inconclusive", "reason_codes": ["duplicate_pair"]}
        seen.add(pair_id)
        if pair.get("independent_confirmation") is not True:
            return {"decision": "inconclusive", "reason_codes": ["missing_independent_confirmation"]}
        if parent.get("scope") != candidate.get("scope"):
            return {"decision": "inconclusive", "reason_codes": ["scope_mismatch"]}
        if parent.get("correctness") != "passed" or candidate.get("correctness") != "passed":
            return {"decision": "reject", "reason_codes": ["correctness"]}
        if parent.get("program_id") and candidate.get("program_id") == parent.get("program_id") and pair.get("program_changed") is not True:
            return {"decision": "inconclusive", "reason_codes": ["same_program_identity"]}
        old, new = float(parent.get("latency", 0)), float(candidate.get("latency", 0))
        if old <= 0 or new <= 0:
            return {"decision": "inconclusive", "reason_codes": ["invalid_latency"]}
        reductions.append(1 - new / old)
    mean = sum(reductions) / len(reductions)
    if mean >= threshold and min(reductions) >= -max_regression:
        return {"decision": "promote", "mean_reduction": mean, "reductions": reductions,
                "pairs": len(pairs)}
    return {"decision": "retain", "mean_reduction": mean, "reductions": reductions,
            "reason_codes": ["threshold_or_regression"]}
