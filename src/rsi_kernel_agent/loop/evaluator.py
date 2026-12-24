"""Independent evaluator boundary used by fixture and live adapters."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping


class ProtectedBoundaryError(PermissionError):
    pass


class IndependentEvaluator:
    def __init__(self, reference_root: str | Path, protected_paths: Iterable[str | Path]):
        self.reference_root = Path(reference_root).resolve()
        self.protected_paths = {Path(p).resolve() for p in protected_paths}

    def check_candidate_changes(self, changes: Mapping[str, Any]) -> dict[str, Any]:
        for rel in changes:
            path = (self.reference_root / rel).resolve()
            if path in self.protected_paths or any(path.is_relative_to(p) for p in self.protected_paths):
                raise ProtectedBoundaryError(f"protected evaluator path: {rel}")
        return {"status": "passed", "checked": sorted(changes)}

    def compare(self, parent: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
        if parent.get("promotion") or candidate.get("promotion"):
            raise ValueError("promotion is owned by evaluator")
        if parent.get("scope") != candidate.get("scope"):
            raise ValueError("scope mismatch")
        if parent.get("correctness") != "passed" or candidate.get("correctness") != "passed":
            return {"status": "rejected", "reason": "correctness"}
        if not parent.get("run_id") or not candidate.get("run_id"):
            return {"status": "rejected", "reason": "missing paired run"}
        old, new = float(parent["latency"]), float(candidate["latency"])
        if old <= 0 or new <= 0:
            return {"status": "rejected", "reason": "invalid latency"}
        return {"status": "passed", "latency_reduction": 1 - new / old,
                "parent_run": parent["run_id"], "candidate_run": candidate["run_id"],
                "scope": parent["scope"]}
