"""Filesystem boundary for isolated candidate and evaluator processes."""
from __future__ import annotations
from pathlib import Path

class IsolationGuard:
    def __init__(self, root: str | Path, forbidden_prefixes=()):
        self.root = Path(root).resolve()
        self.forbidden = tuple(str(x).replace('\\', '/').strip('/') for x in forbidden_prefixes)

    def check_read(self, relative: str) -> dict:
        normalized = relative.replace('\\', '/').lstrip('/')
        if any(normalized == prefix or normalized.startswith(prefix + '/') for prefix in self.forbidden):
            raise PermissionError('forbidden path: ' + relative)
        path = (self.root / normalized).resolve()
        if not path.is_relative_to(self.root):
            raise PermissionError('path escaped isolation root: ' + relative)
        return {'status': 'passed', 'path': str(path)}

    def check_write(self, relative: str) -> dict:
        return self.check_read(relative)
