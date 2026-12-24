"""Atomic, revision-checked commits for local JSON checkpoints."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def commit_json(dest: Path, data, revision, *, label: str):
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + chr(10)).encode()
    with dest.with_suffix(dest.suffix + ".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        actual = hashlib.sha256(dest.read_bytes()).digest() if dest.exists() else None
        if revision != actual:
            raise ValueError(label + " revision conflict")
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
            tmp = Path(out.name)
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
        try:
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
        return hashlib.sha256(raw).digest()
