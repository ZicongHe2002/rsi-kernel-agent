"""Question generation and prediction locking for S2."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class Hypothesis:
    id: str
    claim: str
    alternatives: list[str]
    applicability: dict[str, Any]
    prediction_per_case: dict[str, str]
    expected_ir: dict[str, Any]
    falsifier: str
    cost: dict[str, Any]
    evidence_refs: list[str]


class PredictionLedger:
    def __init__(self):
        # case -> hypothesis_id -> immutable prediction record
        self.predictions: dict[str, dict[str, dict[str, Any]]] = {}
        self.observations: list[dict[str, Any]] = []
        self.plan_id: str | None = None
        self.frozen = False

    def freeze(self, plan_id: str, hypotheses: Iterable[Hypothesis]):
        if self.frozen:
            raise ValueError("predictions are frozen")
        rows = list(hypotheses)
        if not rows or len({row.id for row in rows}) != len(rows):
            raise ValueError("hypothesis ids must be unique")
        self.plan_id = plan_id
        for hypothesis in rows:
            for case, prediction in hypothesis.prediction_per_case.items():
                self.predictions.setdefault(case, {})[hypothesis.id] = {
                    "hypothesis_id": hypothesis.id, "prediction": prediction,
                    "expected_ir": hypothesis.expected_ir, "falsifier": hypothesis.falsifier,
                    "evidence_refs": list(hypothesis.evidence_refs), "plan_id": plan_id,
                }
        self.frozen = True

    def record_result(self, case: str, result: Mapping[str, Any], *, hypothesis_id: str | None = None) -> dict[str, Any]:
        if not self.frozen:
            raise ValueError("predictions must be frozen before results")
        candidates = self.predictions.get(case, {})
        if not candidates:
            return {"status": "unknown_case", "case": case}
        if hypothesis_id is not None and hypothesis_id not in candidates:
            return {"status": "unknown_hypothesis", "case": case, "hypothesis_id": hypothesis_id}
        row = {"case": case, "hypothesis_id": hypothesis_id, "result": dict(result), "plan_id": self.plan_id}
        self.observations.append(row)
        return {"status": "recorded", "case": case, "hypothesis_id": hypothesis_id,
                "prediction": candidates[hypothesis_id]["prediction"] if hypothesis_id else None}

    def snapshot(self) -> dict[str, Any]:
        return {"plan_id": self.plan_id, "frozen": self.frozen, "predictions": self.predictions,
                "observations": list(self.observations)}


def make_questions(evidence: Mapping[str, Any], history: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    questions = []
    checks = [("candidate_exhausted", "候选已耗尽", "是否存在候选库外的新机制", "new discriminating probe"),
              ("predictions_wrong", "预测方向错误", "测量协议或机制解释是否错误", "paired ablation"),
              ("compilation_target_missing", "编译目标缺失", "源码意图是否真的进入 IR", "two compiled expressions"),
              ("benefit_reversal", "不同父版收益反转", "收益是否依赖父版布局", "conditioned retry")]
    for key, label, alternative, experiment in checks:
        if evidence.get(key):
            questions.append({"id": "question:" + key, "known_facts": [label],
                              "missing_evidence": [alternative], "alternatives": [alternative],
                              "minimal_experiment": experiment, "budget": 20,
                              "history_refs": [row.get("id") for row in history if row.get("id")]})
    return questions


def derive_method(description: str, *, existing: set[str]) -> dict[str, Any]:
    text = description.strip()
    lowered = text.casefold()
    known_markers = {"base2", "panel", "normalize", "tree", "fold", "stripe", "rope", "peel"}
    if any(marker in lowered for marker in known_markers) or lowered.startswith("tile="):
        return {"status": "known_or_parameterized", "spec": {"description": text,
                "mechanism_class": "existing_or_parameterized"}}
    if not text or len(text) < 8 or "=" not in text and "->" not in text:
        return {"status": "unverified", "reason": "insufficient_structured_description"}
    # A new name is not enough. The candidate must state the graph rewrite,
    # invariant, numerical boundary, counterexample and target region before it
    # can enter S1 as an agent-discovered method.
    spec = {"formula": text, "preconditions": ["same task contract"],
            "state_invariant": "each output row preserves the reference visible set",
            "rounding_points": ["BF16 input conversion", "FP32 reduction"],
            "minimal_counterexample": "two keys with unequal scores",
            "implementation_cost": {"compile": "unknown", "memory": "unknown"},
            "target_llo": {"region": "main_kernel"}, "existing_mechanisms": sorted(existing),
            "independent_review": "required", "status": "unverified"}
    return {"status": "agent_discovered", "spec": spec}

