"""Build an implementation queue from immutable research reports. No execution."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path


def _has_text(value):
    return isinstance(value, str) and bool(value.strip())


def _candidate(option, kernel, decision, path, sha):
    if not isinstance(option, dict) or type(option.get("template_available")) is not bool:
        raise ValueError("template_available must be an explicit boolean")
    methods = [option.get("method"), (option.get("admission") or {}).get("method")]
    ids = {m.get("method_id") for m in methods if isinstance(m, dict)}
    if len(ids) != 1 or not _has_text(next(iter(ids))):
        raise ValueError("unambiguous method_id is required")
    candidate_id = option.get("id")
    jobs = option.get("measured_jobs")
    if not _has_text(candidate_id):
        raise ValueError("candidate id is required")
    if not isinstance(jobs, list) or not all(map(_has_text, jobs)):
        raise ValueError("measured_jobs must be a list of strings")
    ops = option.get("ops")
    priority = option.get("priority", 0)
    if not isinstance(ops, list) or not ops or not all(map(_has_text, ops)) or type(priority) is not int:
        raise ValueError("invalid recipe or priority")
    checks = option.get("checks") or {}
    derivation = option.get("derivation") or {}
    controls = checks.get("negative_controls")
    checked = (all(type(checks.get(k)) is int and checks[k] == 0 for k in ("failures", "rounded_failures"))
               and type(controls) is int and controls > 0)
    available = option["template_available"]
    status = "measured" if jobs else ("ready" if available else "needs_implementation")
    return {"candidate_id": candidate_id, "kernel": kernel, "method_id": ids.pop(),
            "template_available": available, "measured_jobs": jobs, "ops": ops, "priority": priority,
            "modification": option.get("modification"), "risks": option.get("risks", []),
            "reasons": option.get("reasons", []), "source": str(path), "source_sha256": sha,
            "parent_run": decision.get("parent_run"), "workload_id": decision.get("workload_id"),
            "job_id": decision.get("job_id"), "formula": derivation.get("normal_form"),
            "exclusions": derivation.get("exclusions", []), "historical_math_checks": checked,
            "status": status, "reason_codes": [status]}


def audit_template_queue(paths: Iterable[str | Path]) -> dict:
    rows, reports, seen = [], [], set()
    for raw_path in paths:
        path = Path(raw_path)
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("schema_version") != 1 or not _has_text(data.get("kernel")):
            raise ValueError("unsupported research report or missing kernel")
        if not isinstance(data.get("options"), list) or not data["options"]:
            raise ValueError("research report options are required")
        reports.append({"path": str(path), "sha256": sha})
        for option in data["options"]:
            row = _candidate(option, data["kernel"], data.get("decision", {}), path, sha)
            key = row["kernel"], row["candidate_id"]
            if key in seen:
                raise ValueError("duplicate candidate id within kernel")
            seen.add(key)
            rows.append(row)
    if not reports:
        raise ValueError("no research reports")
    queue = [row for row in rows if row["status"] == "needs_implementation"]
    selected = []
    for kernel in sorted({row["kernel"] for row in queue}):
        eligible = []
        for row in queue:
            if row["kernel"] != kernel:
                continue
            if not (all(_has_text(row[k]) for k in ("parent_run", "workload_id", "formula"))
                    and row["historical_math_checks"] and row["exclusions"] and row["modification"]):
                row["reason_codes"].append("incomplete_parent_or_math_evidence")
            else:
                eligible.append(row)
        eligible.sort(key=lambda r: (len(r["ops"]), -r["priority"], r["candidate_id"]))
        for rank, row in enumerate(eligible, 1):
            row["rank"] = rank
            row["reason_codes"].append("first_implementation" if rank == 1 else "lower_rank")
        selected.extend(eligible[:1])
    return {"schema": "rsi.template-audit.v1", "status": "passed", "reports": reports,
            "ranking": ["checked_parent_and_formula", "fewest_ops", "highest_priority", "candidate_id"],
            "counts": {"reports": len(reports), "candidates": len(rows),
                       "template_available": sum(row["template_available"] for row in rows),
                       "needs_implementation": len(queue), "measured": sum(bool(row["measured_jobs"]) for row in rows)},
            "all_items": rows, "implementation_queue": queue, "selected": selected}


def implementation_plan(paths):
    audit = audit_template_queue(paths)
    return {**audit, "schema": "rsi.implementation-plan.v1", "profile": "missing-template",
            "ready": False, "device_submitted": False, "evidence_kind": "historical",
            "status": "blocked", "missing_dependencies": ["provider", "verified_source", "cpu_and_aot"]}
