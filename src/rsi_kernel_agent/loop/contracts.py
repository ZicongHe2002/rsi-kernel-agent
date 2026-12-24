"""Contracts for the staged RSI loop.

The records in this module are deliberately transport-neutral.  They carry
identity and evidence boundaries, while Method1 and TPU adapters remain in the
workflow layer.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import math
from typing import Any, Mapping

from ..contracts import canonical_json

SCHEMA_VERSION = "rsi.contract.v1"


def _digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _copy(value: Any) -> Any:
    return __import__("json").loads(canonical_json(value))


@dataclass(frozen=True)
class TaskContract:
    task_id: str
    family: str
    input_digest: str
    input_summary: dict[str, Any]
    layout_order: list[str]
    dtype: str
    causal: bool
    mask: str
    outputs: list[str]
    cache_policy: dict[str, Any]
    reference_digest: str
    validator_digest: str
    tolerance: dict[str, float]
    allowed_paths: list[str]
    calls: int
    preprocessing_boundary: str
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return _copy(asdict(self))

    @property
    def digest(self) -> str:
        return _digest(self.to_dict())


@dataclass(frozen=True)
class MeasurementProtocol:
    scope: str
    locator: str
    device: str
    topology: str
    toolchain: dict[str, Any]
    statistics: dict[str, Any]
    drift_limit: float
    promotion_threshold: float
    max_regression: float
    input_weights: dict[str, float]
    schema_version: str = "rsi.measurement.v1"

    def to_dict(self) -> dict[str, Any]:
        return _copy(asdict(self))


@dataclass(frozen=True)
class AgentSnapshot:
    model: str
    revision: str
    prompt_digest: str
    tool_digest: str
    corpus_digest: str
    strategy_digest: str
    template_digest: str
    memory_cutoff: str
    generation: dict[str, Any]
    budget: dict[str, Any]
    schema_version: str = "rsi.agent.v1"

    def to_dict(self) -> dict[str, Any]:
        return _copy(asdict(self))


@dataclass(frozen=True)
class WorkloadFeatures:
    task_id: str
    family: str
    shape: list[int]
    dtype: str
    layout: list[str]
    features: dict[str, Any] = field(default_factory=dict)
    schema_version: str = "rsi.workload.v1"

    def to_dict(self) -> dict[str, Any]:
        return _copy(asdict(self))


@dataclass(frozen=True)
class AttemptContext:
    attempt_id: str
    parent_id: str
    task_id: str
    contract_digest: str
    protocol: dict[str, Any]
    agent_snapshot: dict[str, Any]
    method_sequence: list[str]
    effective_config: dict[str, Any]
    device: str
    compilation_env: dict[str, Any]
    status: str = "planned"
    schema_version: str = "rsi.attempt.v1"

    def to_dict(self) -> dict[str, Any]:
        return _copy(asdict(self))

    @property
    def context_key(self) -> str:
        return _digest({
            "parent_id": self.parent_id,
            "task_id": self.task_id,
            "contract_digest": self.contract_digest,
            "effective_config": self.effective_config,
            "method_sequence": self.method_sequence,
            "device": self.device,
            "compilation_env": self.compilation_env,
            "protocol": self.protocol,
        })


@dataclass(frozen=True)
class EvidenceBinding:
    campaign: str
    job: str
    round: str
    run: str
    candidate: str
    source_digest: str
    effective_config: dict[str, Any]
    fixture_digest: str
    executable_digest: str
    scope: str
    locator: str
    windows: list[str]
    samples: list[str]
    schema_version: str = "rsi.evidence-binding.v1"

    def to_dict(self) -> dict[str, Any]:
        return _copy(asdict(self))


class BindingError(ValueError):
    """Raised only by callers that require a valid binding."""


def _finite_samples(samples: Any) -> bool:
    return isinstance(samples, list) and bool(samples) and all(
        type(x) in (int, float) and math.isfinite(x) and x > 0 for x in samples
    )


def _required_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _expected_scope(contract: Mapping[str, Any]) -> str:
    explicit = contract.get("scope") or contract.get("measurement_scope")
    if explicit in {"main_kernel", "public_call", "host"}:
        return explicit
    return "public_call" if contract.get("family") == "mla_decode" else "main_kernel"


def validate_binding(run: Mapping[str, Any], evidence: Mapping[str, Any], contract: TaskContract | Mapping[str, Any]) -> dict[str, Any]:
    """Validate evidence ownership, executable identity and measurement scope.

    This function is intentionally fail-closed. A file that merely contains a
    latency list cannot become a qualified result. The caller still owns the
    promotion decision and must preserve this receipt with the raw evidence.
    """
    c = contract.to_dict() if isinstance(contract, TaskContract) else dict(contract)
    reasons: list[str] = []
    if run.get("task_id") != c.get("task_id") or evidence.get("task_id") != c.get("task_id"):
        reasons.append("task_mismatch")
    for key in ("candidate_id", "run_id", "context_id"):
        if run.get(key) != evidence.get(key):
            reasons.append(key.removesuffix("_id") + "_mismatch")
    expected_scope = _expected_scope(c)
    if evidence.get("scope") != expected_scope:
        reasons.append("scope_mismatch")
        if evidence.get("scope") == "host" or evidence.get("timing_source") == "host":
            reasons.append("host_time_for_device_scope")
    if not _required_text(evidence.get("locator")):
        reasons.append("missing_locator")
    elif evidence.get("locator") != c.get("family") and evidence.get("locator") not in c.get("outputs", []):
        if expected_scope == "main_kernel" and evidence.get("locator") != "flex_attention_fwd":
            reasons.append("locator_mismatch")
        if c.get("family") == "mla_decode" and evidence.get("locator") != "mla_decode":
            reasons.append("locator_mismatch")
    event_ids = evidence.get("event_ids")
    samples = evidence.get("samples")
    if not isinstance(event_ids, list) or not event_ids or len(event_ids) != len(set(event_ids)):
        reasons.append("duplicate_event_id" if isinstance(event_ids, list) and len(event_ids) != len(set(event_ids)) else "missing_event_ids")
    if not _finite_samples(samples):
        reasons.append("non_finite_sample")
    elif isinstance(event_ids, list) and len(event_ids) != len(samples):
        reasons.append("sample_event_count_mismatch")
    if evidence.get("correctness") != "passed":
        reasons.append("correctness_failed")
    if evidence.get("timing_unit") not in {"us", "ms", "ns"}:
        reasons.append("invalid_timing_unit")
    for key in ("reference_digest", "validator_digest", "input_digest"):
        if not _required_text(evidence.get(key)):
            reasons.append("missing_" + key.removesuffix("_digest"))
    if evidence.get("reference_digest") != c.get("reference_digest"):
        reasons.append("reference_mismatch")
    if evidence.get("validator_digest") != c.get("validator_digest"):
        reasons.append("validator_mismatch")
    if evidence.get("input_digest") != c.get("input_digest"):
        reasons.append("input_identity_mismatch")
    if not _required_text(evidence.get("executable_id")):
        reasons.append("missing_executable")
    if not _required_text(evidence.get("source_digest")):
        reasons.append("missing_source_digest")
    if evidence.get("program_mismatch"):
        reasons.append("program_mismatch")
    if evidence.get("lse_present") is False and any(str(item).casefold() == "lse" for item in c.get("outputs", [])):
        reasons.append("missing_lse")
    if evidence.get("cache_unchanged_outside_region") is False:
        reasons.append("cache_alias_violation")
    if evidence.get("protected_changes") or run.get("protected_changes"):
        reasons.append("protected_path_mutation")
    unique = list(dict.fromkeys(reasons))
    return {"status": "passed" if not unique else "rejected", "reason_codes": unique,
            "contract_digest": _digest(c), "run_id": run.get("run_id"), "evidence_id": evidence.get("id"),
            "expected_scope": expected_scope}


def require_binding(run: Mapping[str, Any], evidence: Mapping[str, Any], contract: TaskContract | Mapping[str, Any]) -> dict[str, Any]:
    result = validate_binding(run, evidence, contract)
    if result["status"] != "passed":
        raise BindingError(", ".join(result["reason_codes"]))
    return result

