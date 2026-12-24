"""Persistent, compare-and-swap batch ledger for Method1 preparation and resume."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class BatchLedger:
    parent_id: str
    budget: int
    records: dict[str, dict[str, Any]] = field(default_factory=dict)
    consumed: int = 0
    current_parent: str | None = None
    schema_version: str = "rsi.batch-ledger.v1"

    def __post_init__(self):
        self._recompute_consumed()

    def _recompute_consumed(self) -> None:
        self.consumed = sum(1 for row in self.records.values() if row.get("charged", True))

    def reserve(self, candidate_id: str, idempotency_key: str, *, parent_id: str | None = None) -> dict[str, Any]:
        if not candidate_id or not idempotency_key:
            return {"status": "rejected", "reason": "missing_identity"}
        if parent_id is not None and parent_id != self.parent_id:
            return {"status": "parent_conflict", "expected": self.parent_id, "actual": parent_id}
        existing = self.records.get(candidate_id)
        if existing is not None:
            if existing["idempotency_key"] == idempotency_key:
                return {"status": "duplicate", "candidate_id": candidate_id, "state": existing["state"]}
            return {"status": "conflict", "candidate_id": candidate_id}
        for key, row in self.records.items():
            if row.get("idempotency_key") == idempotency_key and key != candidate_id:
                return {"status": "conflict", "candidate_id": candidate_id, "existing_candidate": key}
        if self.consumed >= self.budget:
            return {"status": "budget_exhausted", "candidate_id": candidate_id}
        self.records[candidate_id] = {"idempotency_key": idempotency_key, "state": "reserved",
                                      "charged": True, "parent_id": self.parent_id}
        self._recompute_consumed()
        return {"status": "reserved", "candidate_id": candidate_id}

    def commit(self, candidate_id: str, job_id: str) -> dict[str, Any]:
        row = self.records.get(candidate_id)
        if row is None:
            return {"status": "unknown_candidate"}
        if not job_id:
            return {"status": "rejected", "reason": "missing_job_id"}
        if row.get("state") == "committed":
            return {"status": "duplicate", "candidate_id": candidate_id} if row.get("job_id") == job_id else {"status": "conflict", "candidate_id": candidate_id}
        if row.get("state") == "submission_unknown":
            return {"status": "submission_unknown", "candidate_id": candidate_id}
        if row.get("state") not in {"reserved", "submitted"}:
            return {"status": "invalid_state", "candidate_id": candidate_id, "state": row.get("state")}
        row.update(state="committed", job_id=job_id)
        return {"status": "committed", "candidate_id": candidate_id, "job_id": job_id}

    def mark_unknown(self, candidate_id: str, reason: str) -> dict[str, Any]:
        row = self.records.get(candidate_id)
        if row is None:
            return {"status": "unknown_candidate"}
        row.update(state="submission_unknown", reason=reason)
        return {"status": "submission_unknown", "candidate_id": candidate_id}

    def resume(self, candidate_id: str) -> dict[str, Any]:
        row = self.records.get(candidate_id)
        if row is None:
            return {"status": "unknown_candidate"}
        if row.get("state") == "submission_unknown":
            return {"status": "submission_unknown", "candidate_id": candidate_id,
                    "action": "query_existing_submission"}
        return {"status": row.get("state"), "candidate_id": candidate_id, "job_id": row.get("job_id")}

    def apply_parent(self, parent_id: str) -> dict[str, Any]:
        if parent_id != self.parent_id:
            return {"status": "parent_conflict", "expected": self.parent_id, "actual": parent_id}
        self.current_parent = parent_id
        return {"status": "passed", "parent_id": parent_id}

    def snapshot(self) -> dict[str, Any]:
        self._recompute_consumed()
        return {"schema_version": self.schema_version, "parent_id": self.parent_id, "budget": self.budget,
                "records": self.records, "consumed": self.consumed, "current_parent": self.current_parent}

    def save(self, path: str | Path) -> None:
        dest = Path(path); dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(dest.suffix + ".tmp")
        temp.write_text(json.dumps(self.snapshot(), sort_keys=True, indent=2) + chr(10), encoding="utf-8")
        temp.replace(dest)

    @classmethod
    def load(cls, path: str | Path) -> "BatchLedger":
        row = json.loads(Path(path).read_text(encoding="utf-8"))
        if row.get("schema_version") != "rsi.batch-ledger.v1":
            raise ValueError("unsupported batch ledger")
        return cls(parent_id=row["parent_id"], budget=int(row["budget"]),
                   records=dict(row.get("records", {})), current_parent=row.get("current_parent"))
