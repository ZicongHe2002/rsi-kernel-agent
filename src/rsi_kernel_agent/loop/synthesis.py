"""Controlled implementation synthesis for methods without a template."""
from __future__ import annotations

import ast
import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable


@dataclass(frozen=True)
class ImplementationSpec:
    method_id: str
    source_kind: str
    formula: str
    preconditions: list[str]
    allowed_paths: list[str]
    allowed_symbols: list[str]
    inputs: list[str]
    outputs: list[str]
    risks: list[str]
    expected_resources: dict[str, Any]
    target_llo: dict[str, Any]
    tests: list[str]
    parent_digest: str

    def to_dict(self):
        return asdict(self)


def _normal_path(raw: str) -> str:
    path = raw.split("\t", 1)[0].split(" ", 1)[0]
    return path.removeprefix("a/").removeprefix("b/")


def _safe_relative(path: str) -> bool:
    parsed = PurePosixPath(path)
    return bool(path) and not parsed.is_absolute() and ".." not in parsed.parts and "\\" not in path


def source_digest(root: str | Path, paths: Iterable[str]) -> str:
    """Hash the exact source files in stable path order."""
    root = Path(root)
    digest = hashlib.sha256()
    for raw in sorted(set(paths)):
        path = _normal_path(raw)
        if not _safe_relative(path):
            raise ValueError("unsafe source path")
        file = root / path
        if not file.is_file() or file.is_symlink():
            raise ValueError(f"missing or linked source file: {path}")
        digest.update(path.encode())
        digest.update(b"\0")
        digest.update(file.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _changed_paths(patch: str) -> list[str]:
    headers = [line for line in patch.splitlines() if line.startswith(("--- ", "+++ "))]
    if len(headers) != 2:
        return []
    return [_normal_path(line[4:]) for line in headers]


def validate_patch(spec: ImplementationSpec, patch: str) -> dict[str, Any]:
    if not patch or not patch.strip():
        return {"status": "rejected", "reason": "empty_diff"}
    lines = patch.splitlines()
    headers = [line for line in lines if line.startswith(("--- ", "+++ "))]
    if len(headers) != 2:
        return {"status": "rejected", "reason": "invalid_unified_diff", "detail": "two file headers required"}
    paths = _changed_paths(patch)
    if paths[0] != paths[1] or paths[0] not in spec.allowed_paths:
        return {"status": "rejected", "reason": "protected_path", "paths": paths}
    if not all(_safe_relative(path) for path in paths):
        return {"status": "rejected", "reason": "unsafe_path", "paths": paths}
    hunks = [line for line in lines if line.startswith("@@ ") and "@@" in line[3:]]
    changes = [line for line in lines if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))]
    if not hunks or not changes:
        return {"status": "rejected", "reason": "invalid_unified_diff", "detail": "hunk and changed lines required"}
    if not any(line.startswith("+") and line[1:].strip() for line in changes):
        return {"status": "rejected", "reason": "empty_addition"}
    if all(line.startswith("+") and line[1:].strip() == "pass" for line in changes):
        return {"status": "rejected", "reason": "placeholder_diff"}
    lowered = patch.casefold()
    if any(token in lowered for token in ("credentials", "secret", "private_key", "test_set")):
        return {"status": "rejected", "reason": "protected_contract"}
    return {"status": "passed", "paths": sorted(set(paths)), "hunks": len(hunks), "changed_lines": len(changes)}


def _parse_hunk_header(header: str) -> tuple[int, int, int, int]:
    body = header[3:].split("@@", 1)[0].strip()
    old, new = body.split(" ", 1)

    def parse(value: str) -> tuple[int, int]:
        value = value[1:]
        if "," in value:
            start, count = value.split(",", 1)
        else:
            start, count = value, "1"
        return int(start), int(count)

    old_start, old_count = parse(old)
    new_start, new_count = parse(new)
    return old_start, old_count, new_start, new_count


def _apply_unified_diff(original: list[str], patch: str) -> list[str]:
    lines = patch.splitlines(keepends=True)
    hunk_indexes = [index for index, line in enumerate(lines) if line.startswith("@@ ")]
    if not hunk_indexes:
        raise ValueError("diff contains no hunks")
    output: list[str] = []
    cursor = 0
    for position, hunk_index in enumerate(hunk_indexes):
        old_start, old_count, _, _ = _parse_hunk_header(lines[hunk_index].rstrip("\n"))
        target = old_start - 1
        if target < cursor or target > len(original):
            raise ValueError("hunk position is outside parent source")
        output.extend(original[cursor:target])
        cursor = target
        end = hunk_indexes[position + 1] if position + 1 < len(hunk_indexes) else len(lines)
        consumed = 0
        for raw in lines[hunk_index + 1:end]:
            if raw.startswith("\\"):
                continue
            if not raw:
                raise ValueError("malformed hunk line")
            marker, text = raw[0], raw[1:]
            if marker == " ":
                if cursor >= len(original) or original[cursor] != text:
                    raise ValueError("context does not match parent source")
                output.append(original[cursor])
                cursor += 1
                consumed += 1
            elif marker == "-":
                if cursor >= len(original) or original[cursor] != text:
                    raise ValueError("removed line does not match parent source")
                cursor += 1
                consumed += 1
            elif marker == "+":
                output.append(text)
            else:
                raise ValueError("unsupported unified diff marker")
        if consumed != old_count:
            raise ValueError("hunk source count mismatch")
    output.extend(original[cursor:])
    return output


def _top_level_nodes(tree: ast.Module) -> dict[str, ast.AST]:
    result: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            result[node.name] = node
    return result


def _module_statements(tree: ast.Module) -> list[str]:
    return [ast.dump(node, include_attributes=False) for node in tree.body
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]


def _source_gate(spec: ImplementationSpec, parent: Path, candidate: Path) -> str | None:
    path = _normal_path(spec.allowed_paths[0])
    parent_tree = ast.parse((parent / path).read_text(encoding="utf-8"))
    candidate_tree = ast.parse((candidate / path).read_text(encoding="utf-8"))
    old_nodes, new_nodes = _top_level_nodes(parent_tree), _top_level_nodes(candidate_tree)
    changed_names = {name for name in set(old_nodes) | set(new_nodes)
                     if ast.dump(old_nodes.get(name), include_attributes=False) !=
                     ast.dump(new_nodes.get(name), include_attributes=False)}
    if changed_names - set(spec.allowed_symbols):
        return "protected_symbol"
    if _module_statements(parent_tree) != _module_statements(candidate_tree):
        return "protected_symbol"
    for name in set(old_nodes) & set(new_nodes) & set(spec.allowed_symbols):
        old, new = old_nodes[name], new_nodes[name]
        if isinstance(old, (ast.FunctionDef, ast.AsyncFunctionDef)) and isinstance(new, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.dump(old.args, include_attributes=False) != ast.dump(new.args, include_attributes=False):
                return "protected_signature"
    if ast.dump(parent_tree, include_attributes=False) == ast.dump(candidate_tree, include_attributes=False):
        return "unchanged_program"
    return None


def validate_candidate_source(spec: ImplementationSpec, root: str | Path, *, parent_digest: str | None = None,
                              parent_root: str | Path | None = None) -> dict[str, Any]:
    root = Path(root)
    actual_digest = source_digest(root, spec.allowed_paths)
    if parent_digest is not None and actual_digest != parent_digest:
        return {"status": "rejected", "reason": "parent_digest_mismatch", "actual": actual_digest, "expected": parent_digest}
    syntax = {}
    symbols: set[str] = set()
    for raw in spec.allowed_paths:
        path = root / _normal_path(raw)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError) as error:
            return {"status": "rejected", "reason": "syntax_error", "detail": str(error)}
        syntax[raw] = "passed"
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                symbols.add(node.name)
    missing = sorted(set(spec.allowed_symbols) - symbols)
    if missing:
        return {"status": "rejected", "reason": "symbol_missing", "symbols": missing}
    if parent_root is not None:
        reason = _source_gate(spec, Path(parent_root), root)
        if reason is not None:
            return {"status": "rejected", "reason": reason}
    return {"status": "passed", "source_digest": actual_digest, "syntax": syntax, "symbols": sorted(symbols)}


def apply_patch_to_isolated(spec: ImplementationSpec, parent_root: str | Path, candidate_root: str | Path, patch: str, *, expected_parent_digest: str | None = None) -> dict[str, Any]:
    verdict = validate_patch(spec, patch)
    if verdict["status"] != "passed":
        return verdict
    parent_root, candidate_root = Path(parent_root), Path(candidate_root)
    expected = expected_parent_digest or (spec.parent_digest if len(spec.parent_digest) == 64 else None)
    try:
        if expected is not None:
            actual_parent = source_digest(parent_root, spec.allowed_paths)
            if actual_parent != expected:
                return {"status": "rejected", "reason": "parent_digest_mismatch", "actual": actual_parent, "expected": expected}
        if candidate_root.exists():
            return {"status": "rejected", "reason": "candidate_exists"}
        shutil.copytree(parent_root, candidate_root)
        path = _normal_path(verdict["paths"][0])
        source = candidate_root / path
        patched = _apply_unified_diff(source.read_text(encoding="utf-8").splitlines(keepends=True), patch)
        source.write_text("".join(patched), encoding="utf-8")
        checked = validate_candidate_source(spec, candidate_root, parent_root=parent_root)
        if checked["status"] != "passed":
            shutil.rmtree(candidate_root)
            return checked
        return {**verdict, **checked, "status": "applied", "candidate_root": str(candidate_root)}
    except (OSError, ValueError, UnicodeError) as error:
        if candidate_root.exists():
            shutil.rmtree(candidate_root)
        return {"status": "rejected", "reason": "apply_failed", "detail": str(error)}


def synthesize_from_provider(spec: ImplementationSpec, provider: Callable[[ImplementationSpec, dict[str, Any]], str] | None,
                             *, max_attempts: int = 3) -> dict[str, Any]:
    if provider is None:
        return {"status": "blocked", "reason": "provider_unconfigured", "attempts": 0,
                "implementation_spec": spec.to_dict(), "attempt_ledger": []}
    attempts = []
    feedback: dict[str, Any] = {}
    last_reason = None
    for index in range(min(max_attempts, 3)):
        patch = provider(spec, feedback)
        verdict = validate_patch(spec, patch)
        attempts.append({"attempt": index + 1, "charged": True, "verdict": verdict})
        if verdict["status"] == "passed":
            return {"status": "generated", "attempts": index + 1, "patch": patch,
                    "history": attempts, "attempt_ledger": attempts, "implementation_spec": spec.to_dict()}
        reason = verdict["reason"]
        if reason == last_reason:
            return {"status": "failed", "reason": "repeated_failure", "attempts": len(attempts),
                    "history": attempts, "attempt_ledger": attempts, "implementation_spec": spec.to_dict()}
        last_reason = reason
        feedback = {"failure": reason}
    return {"status": "failed", "reason": "attempt_limit", "attempts": len(attempts),
            "history": attempts, "attempt_ledger": attempts, "implementation_spec": spec.to_dict()}


def write_synthesis_receipt(path: str | Path, spec: ImplementationSpec, result: dict[str, Any], *, stage: str = "generated") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt = {"schema": "rsi.synthesis.v2", "stage": stage, "implementation_spec": spec.to_dict(), "result": result}
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
