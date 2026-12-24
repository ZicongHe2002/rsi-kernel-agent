"""Read-only inventory and evidence-bound historical replay helpers for S0."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
from typing import Any


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(root), *args], text=True, capture_output=True, check=False)
    return result.stdout.strip()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + chr(10), encoding="utf-8")
    temp.replace(path)


_SKIP_DIRS = {
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", ".tox", "node_modules", ".eggs", "build", "dist", ".artifacts",
}
_ALLOWED_SUFFIXES = {".py", ".md", ".json", ".toml", ".yaml", ".yml"}


def _scan_files(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    files: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for current, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        dirnames[:] = sorted(name for name in dirnames if name not in _SKIP_DIRS and not (current_path / name).is_symlink())
        for name in sorted(filenames):
            path = current_path / name
            try:
                info = path.lstat()
                if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode) or path.suffix not in _ALLOWED_SUFFIXES:
                    continue
                rel_path = path.relative_to(root)
                if any(part.casefold() in {"secret", "secrets", "credential", "credentials", "token"} for part in rel_path.parts):
                    continue
                files.append({"path": rel_path.as_posix(), "sha256": _sha(path), "size": info.st_size})
            except (OSError, ValueError) as exc:
                errors.append({"path": str(path), "error": type(exc).__name__})
    return files, errors


def build_inventory(root: str | Path, out: str | Path) -> dict[str, Any]:
    root = Path(root).resolve()
    out = Path(out)
    files, scan_errors = _scan_files(root)
    repos = []
    candidates = [root]
    try:
        candidates.extend(p for p in root.iterdir() if p.is_dir() and not p.is_symlink())
    except OSError as exc:
        scan_errors.append({"path": str(root), "error": type(exc).__name__})
    for candidate in candidates:
        try:
            if not (candidate / ".git").exists():
                continue
            repos.append({"path": candidate.relative_to(root).as_posix() or ".",
                          "root": _git(candidate, "rev-parse", "--show-toplevel"),
                          "commit": _git(candidate, "rev-parse", "HEAD"),
                          "status": _git(candidate, "status", "--short", "--branch").splitlines()})
        except (OSError, ValueError):
            continue
    data_gaps = ["scan_errors_present"] if scan_errors else []
    inventory = {"schema_version": "rsi.inventory.v2", "created_utc": datetime.now(timezone.utc).isoformat(),
                 "root": str(root), "repositories": repos, "files": files, "scan_errors": scan_errors,
                 "skipped_directories": sorted(_SKIP_DIRS),
                 "test_commands": ["python tools/verify.py smoke", "python -m pytest -q tests/rsi_loop"],
                 "data_gaps": data_gaps, "secret_policy": "symlinks, credential-like paths and values are omitted"}
    _write_json(out / "inventory.json", inventory)
    lines = ["# RSI loop repository map", "", f"Generated from `{root}`.", "", "## Repositories"]
    for repo in repos:
        lines.append(f"- `{repo['path']}` at `{repo['commit']}` with {len(repo['status'])} status lines")
    lines += ["", "## Responsibility mapping", "", "| plan area | current entry | status |", "|---|---|---|",
              "| contracts and evidence | `src/rsi_kernel_agent/contracts.py`, `loop/contracts.py` | implemented |",
              "| research selection | `src/rsi_kernel_agent/workflow/tpu_research.py` | compatibility path |",
              "| Method1 execution | `tools/tpu_method1.py` | existing adapter |",
              "| Flex and MLA Decode | `PallasKernels/` and `loop/flex.py` | contract-bound experiment designer |",
              "| evaluator | `src/rsi_kernel_agent/loop/evaluator.py` | independent boundary |",
              "", "## Scan boundary", "", f"- files hashed: `{len(files)}`",
              f"- scan errors: `{len(scan_errors)}`", "- historical artifacts are read only through explicit replay readers"]
    (out / "repo-map.md").write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
    return {"status": "passed" if not scan_errors else "degraded", "inventory": inventory, "out": str(out)}


def _archive_paths(root: Path, suite: str) -> list[Path]:
    if suite == "history":
        return [root / ".artifacts" / "tpu-campaign-20261214" / "round-10" / "controller-variants.json",
                root / ".artifacts" / "tpu-campaign-20261214" / "round-10" / "evidence" / "report.json",
                root / ".artifacts" / "flex-packed16-e74c691" / "memory-receipt.json"]
    if suite == "r10":
        return [root / ".artifacts" / "tpu-campaign-20261214" / "round-10" / "controller-variants.json",
                root / ".artifacts" / "tpu-campaign-20261214" / "round-10" / "evidence" / "report.json"]
    if suite == "flex1451":
        return [root / ".artifacts" / "flex-packed16-e74c691" / "memory-receipt.json"]
    if suite == "memory-v2":
        return [root / ".artifacts" / "flex-kmem-1451" / "memory" / "manifest.json"]
    return []


def _read_json(path: Path) -> tuple[Any | None, str | None]:
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, type(exc).__name__


def _replay_r10(root: Path) -> dict[str, Any]:
    report_path = root / ".artifacts" / "tpu-campaign-20261214" / "round-10" / "evidence" / "report.json"
    variants_path = root / ".artifacts" / "tpu-campaign-20261214" / "round-10" / "controller-variants.json"
    report, report_error = _read_json(report_path)
    variants, variants_error = _read_json(variants_path)
    reasons = []
    if report_error or variants_error:
        reasons.append("json_unreadable")
    if not isinstance(report, dict) or not isinstance(report.get("rows"), list):
        reasons.append("missing_report_rows")
    if not isinstance(report, dict) or report.get("round_id") != "round-10" or report.get("round_status") != "completed":
        reasons.append("round_identity_mismatch")
    coverage = report.get("coverage", {}) if isinstance(report, dict) else {}
    expected = {"attempted": 33, "qualified_calls": 33, "raw_windows": 99}
    for key, value in expected.items():
        if coverage.get(key) != value:
            reasons.append(f"coverage_{key}_mismatch")
    if not isinstance(variants, dict) or set(variants) != {"gqa_fwd", "mla_decode", "mla_fwd"}:
        reasons.append("kernel_variant_set_mismatch")
    for kernel, row in (variants if isinstance(variants, dict) else {}).items():
        if not isinstance(row, dict) or row.get("round") != 10 or row.get("type") != "method1.structural_batch.v1":
            reasons.append(f"variant_identity_{kernel}")
    rows = report.get("rows", []) if isinstance(report, dict) else []
    raw_window_count = 0
    sample_count = 0
    if not isinstance(rows, list) or len(rows) != 33:
        reasons.append("incorrect_run_inventory")
    for row in rows if isinstance(rows, list) else ():
        if not isinstance(row, dict) or len(row.get("profile", {}).get("windows", [])) != 3:
            reasons.append("missing_run_windows")
            continue
        for window in row["profile"]["windows"]:
            samples = window.get("samples_ps", [])
            raw_window_count += 1
            sample_count += len(samples)
            if len(samples) != 20 or any(type(t) is not int or t <= 0 for t in samples):
                reasons.append("window_sample_count_mismatch")
    feedback_path = root / ".artifacts" / "tpu-campaign-20261214" / "round-10" / "history" / "memory-1419-receipt.json"
    feedback, feedback_error = _read_json(feedback_path)
    if feedback_error or not isinstance(feedback, dict):
        reasons.append("feedback_receipt_unreadable")
    feedback_count = feedback.get("records", {}).get("FeedbackSnapshot", feedback.get("feedback_snapshots")) if isinstance(feedback, dict) else None
    if feedback_count != 3:
        reasons.append("feedback_snapshot_count_mismatch")
    stats = {"full_calls": coverage.get("attempted"), "raw_windows": raw_window_count,
             "device_samples": sample_count, "feedback_snapshots": feedback_count,
             "kernels": sorted(variants) if isinstance(variants, dict) else []}
    if stats["full_calls"] != 33 or stats["raw_windows"] != 99 or stats["device_samples"] != 1980:
        reasons.append("call_or_sample_count_mismatch")
    return {"status": "passed" if not reasons else "blocked", "stats": stats, "reasons": reasons,
            "source_files": [str(variants_path), str(report_path)]}


def _replay_flex(root: Path, *, check_public=False) -> dict[str, Any]:
    path = root / ".artifacts" / "flex-packed16-e74c691" / "memory-receipt.json"
    data, error = _read_json(path)
    reasons = []
    if error or not isinstance(data, dict):
        reasons.append("json_unreadable")
    data = data if isinstance(data, dict) else {}
    snapshot = data.get("snapshot", {})
    bindings = data.get("bindings", []) if isinstance(data, dict) else []
    if snapshot.get("record_count") != 2304 or snapshot.get("high_watermark") != 2304:
        reasons.append("snapshot_count_mismatch")
    if len(bindings) != 320 or data.get("qualified") != 320:
        reasons.append("binding_count_mismatch")
    if data.get("job_id") != 1451 or snapshot.get("version") != 2:
        reasons.append("snapshot_identity_mismatch")
    stats = {"job_id": data.get("job_id"), "snapshot_records": snapshot.get("record_count"),
             "unique_runs": len({row.get("run") for row in bindings if isinstance(row, dict) and row.get("run")}),
             "evaluation_bundles": len({row.get("evaluation") for row in bindings if isinstance(row, dict) and row.get("evaluation")}),
             "bindings": len(bindings), "qualified": data.get("qualified"),
             "snapshot_id": snapshot.get("id"), "workflow_result_v1": 0, "evidence_kind": "archived"}
    effects = []
    if not reasons:
        from .memory_archive import read_flex_snapshot
        from zipfile import BadZipFile
        try:
            verified, effects = read_flex_snapshot(root, data, check_public=check_public)
            stats.update(verified)
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, BadZipFile) as exc:
            reasons.append("invalid_frozen_memory:" + type(exc).__name__)
    return {"status": "passed" if not reasons else "blocked", "stats": stats, "reasons": reasons,
            "effects": effects, "source_files": [str(path)]}


def replay_history(root: str | Path, suite: str, *, actual_if_present: bool = False, require_archives: bool = False) -> dict[str, Any]:
    root = Path(root).resolve()
    expected = _archive_paths(root, suite)
    present = [str(p) for p in expected if p.is_file()]
    missing = [str(p) for p in expected if not p.is_file()]
    if not expected:
        missing = [f"archive definition for suite {suite}"]
    details = {}
    if not missing and (actual_if_present or require_archives):
        if suite in {"history", "r10"}:
            details["r10"] = _replay_r10(root)
        if suite in {"history", "flex1451", "memory-v2"}:
            details["flex1451"] = _replay_flex(root, check_public=suite == "memory-v2")
    replay_reasons = missing + [f"{name}:{reason}" for name, value in details.items() for reason in value.get("reasons", [])]
    status = "passed" if details and not replay_reasons else "blocked"
    return {"status": status, "exit_code": 0 if status == "passed" else (3 if require_archives else 0),
            "suite": suite, "actual_if_present": actual_if_present, "present_archives": present,
            "missing_archives": missing, "details": details,
            "archived_replay": "passed" if status == "passed" else "blocked",
            "evidence_kind": "archived" if status == "passed" else "synthetic",
            "message": "archive parsed and statistics recomputed" if status == "passed" else "archive presence is insufficient for a replay pass"}

