"""Persist round-10 local AOT/LLOscope evidence and verify Memory recovery.

This records compiler/static evidence only. It never creates a device Run or
promotes a winner. The existing round-10 Memory preflight database is updated
idempotently with one note Decision per kernel and content-addressed evidence.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import tempfile
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from tpu_method1 import read, require, sha, write

from rsi_kernel_agent.contracts import ArtifactRef, Decision
from rsi_kernel_agent.memory import MemoryReader
from rsi_kernel_agent.store import ExperimentStore

D = ROOT / ".artifacts/tpu-campaign-20261214/round-10"
W = Path.home() / ".cache/rsi-campaign-20261214"
MEM = W / "round-10/memory"
A = D / "aot-lloscope"
KERNELS = ("gqa_fwd", "mla_decode", "mla_fwd")


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def db_counts(path):
    with closing(sqlite3.connect(path)) as con:
        # Keep tuple rows for integrity_check.
        counts = dict(con.execute("select kind,count(*) from records group by kind"))
        integrity = con.execute("pragma integrity_check").fetchall()
        foreign = con.execute("pragma foreign_key_check").fetchall()
    return counts, integrity, foreign


def artifact(store, path):
    data = path.read_bytes()
    ref = store.artifacts.put(data)
    store.artifacts.verify(ref)
    return {
        "ref": asdict(ref),
        "path": path.relative_to(ROOT).as_posix(),
        "bytes": len(data),
        "sha256": file_digest(path),
    }


def build_evidence(store, summary):
    refs = {}
    for cid in summary["candidate_rows"]:
        folder = A / cid
        files = []
        for p in sorted(folder.glob("*.txt")):
            files.append(artifact(store, p))
        for name in ("after.hlo", "compile.json", "lloscope.json"):
            p = folder / name
            if p.is_file():
                files.append(artifact(store, p))
        refs[cid] = files
    for p in (A / "summary.json", D / "state/round-skills.json", D / "state/seal.json"):
        refs[p.name] = [artifact(store, p)]
    return refs


def iter_artifact_refs(value):
    if isinstance(value, dict):
        ref = value.get("ref")
        if isinstance(ref, dict) and set(ref) == {"digest", "size"}:
            yield ArtifactRef(**ref)
        for item in value.values():
            yield from iter_artifact_refs(item)
    elif isinstance(value, list):
        for item in value:
            yield from iter_artifact_refs(item)


def recover_and_check(store, snapshot_ids, decision_ids, root):
    target = root / "memory-aot-recovery.sqlite3"
    if target.exists():
        target.unlink()
    with (
        closing(sqlite3.connect(MEM / "store.sqlite3")) as src,
        closing(sqlite3.connect(target)) as dst,
    ):
        src.backup(dst)
    counts, integrity, foreign = db_counts(target)
    require(integrity == [("ok",)] and not foreign, "Memory recovery integrity failed")

    # Copy only the current round's referenced immutable evidence into the
    # disposable recovery root, then verify it through the recovered store.
    artifact_keys = set()
    copied_bytes = 0
    for did in decision_ids:
        record = store.get(did)
        for ref in iter_artifact_refs(record.details):
            key = (ref.digest, ref.size)
            if key in artifact_keys:
                continue
            artifact_keys.add(key)
            data = store.artifacts.read(ref)
            destination = root / "artifacts" / "sha256" / ref.digest[:2] / ref.digest
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            require(
                len(data) == ref.size
                and hashlib.sha256(data).hexdigest() == ref.digest,
                "Recovered artifact integrity failed",
            )
            copied_bytes += len(data)

    restored = ExperimentStore(target, root / "artifacts")
    recovered_refs = set()
    for task_id, sid, did in snapshot_ids:
        snap = restored.snapshot_page(sid, limit=10000)
        require(
            snap["complete"]
            and any(getattr(r, "id", None) == did for r in snap["records"]),
            "Recovered snapshot missing AOT decision",
        )
        record = restored.get(did)
        require(record.id == did, "Recovered Decision missing")
        for ref in iter_artifact_refs(record.details):
            restored.artifacts.verify(ref)
            recovered_refs.add((ref.digest, ref.size))
    require(recovered_refs == artifact_keys, "Recovered LLOscope evidence refs differ")
    return target, counts, len(recovered_refs), copied_bytes


def run():
    require(
        (MEM / "store.sqlite3").is_file() and (MEM / "provenance").is_file(),
        "Missing Memory preflight database",
    )
    summary = read(A / "summary.json")
    require(
        summary["candidates"] == 18
        and summary["units"] == 24
        and summary["passes"] == 96,
        "Incomplete AOT LLOscope",
    )
    store = ExperimentStore(MEM / "store.sqlite3", MEM / "artifacts")
    before, _i, _f = db_counts(MEM / "store.sqlite3")
    refs = build_evidence(store, summary)
    round_meta = {
        "round_id": "round-10",
        "scope": "local_v6e_aot",
        "device_measurements": 0,
        "tpu_run_created": False,
        "runtime_link": "unverified",
        "winner": None,
        "plan_sha256": sha(D / "state/plan.json"),
        "seal_sha256": read(D / "state/seal.json")["sha256"],
        "lloscope_sdk": "0.3.4",
        "compiler": {
            "jax": "0.8.1",
            "jaxlib": "0.8.1",
            "libtpu": "0.0.30",
            "topology": "v6e:1x1",
        },
        "summary_ref": None,
        "candidate_count": 18,
        "unit_count": 24,
        "pass_count": 96,
    }
    summary_path = D / "history/memory-aot-analysis.json"
    write(summary_path, round_meta | {"candidate_rows": summary["candidate_rows"]})
    summary_ref = artifact(store, summary_path)
    round_meta["summary_ref"] = summary_ref
    write(summary_path, round_meta | {"candidate_rows": summary["candidate_rows"]})
    summary_ref = artifact(store, summary_path)
    round_meta["summary_ref"] = summary_ref
    snapshot_ids = []
    decision_ids = []
    controllers = read(D / "controller-variants.json")
    for kernel in KERNELS:
        task_id = "tpu-" + kernel
        strategy = controllers[kernel]["strategy_id"]
        store.get(task_id)
        store.get(strategy)
        rows = [
            cid
            for cid, row in summary["candidate_rows"].items()
            if row["kernel"] == kernel
        ]
        details = {
            "round_id": "round-10",
            "scope": "local_v6e_aot",
            "strategy_id": strategy,
            "parent_job_id": 1303,
            "candidates": rows,
            "evidence_refs": {cid: refs[cid] for cid in rows},
            "round_evidence_ref": summary_ref,
            "skills_ref": refs["round-skills.json"][0],
            "plan_sha256": round_meta["plan_sha256"],
            "seal_sha256": round_meta["seal_sha256"],
            "device_measurements": 0,
            "tpu_run_created": False,
            "runtime_link": "unverified",
            "analysis_status": "parsed",
            "performance_status": "pending",
            "selection": None,
            "reason": "Local v6e AOT compile and LLOscope static analysis only. Awaiting real TPU timing.",
        }
        rec = Decision(
            "decision-round-10-aot-lloscope-" + kernel,
            task_id,
            "note",
            strategy,
            "Persist round-10 v6e AOT and LLOscope evidence without device promotion.",
            details,
        )
        store.append(rec, "round-10-aot-lloscope-" + kernel)
        decision_ids.append(rec.id)
        snap = store.create_snapshot(
            task_id, "round-10-aot-lloscope-snapshot-" + kernel
        )
        view = MemoryReader(store).open_snapshot(snap["id"])
        records = view.histories([strategy])[strategy]["records"]
        require(
            any(row["payload"]["id"] == rec.id for row in records),
            "AOT Decision absent from Memory snapshot",
        )
        snapshot_ids.append((task_id, snap["id"], rec.id))
    with tempfile.TemporaryDirectory(dir=str(D / "history")) as tmp:
        target, _recovered_counts, recovered_artifacts, recovered_bytes = (
            recover_and_check(store, snapshot_ids, decision_ids, Path(tmp))
        )
        recovery_sha = sha(target)
        recovery_bytes = target.stat().st_size
    after, _i, _f = db_counts(MEM / "store.sqlite3")
    receipt = {
        "round_id": "round-10",
        "scope": "local_v6e_aot",
        "database": str(MEM / "store.sqlite3"),
        "database_sha256": sha(MEM / "store.sqlite3"),
        "before_counts": before,
        "after_counts": after,
        "decision_ids": decision_ids,
        "snapshots": [
            {"task_id": t, "snapshot_id": s, "decision_id": d}
            for t, s, d in snapshot_ids
        ],
        "aot_lloscope": {
            "summary_sha256": sha(A / "summary.json"),
            "candidates": 18,
            "units": 24,
            "passes": 96,
            "compiler": round_meta["compiler"],
            "runtime_link": "unverified",
            "device_measurements": 0,
        },
        "recovery_verified": True,
        "recovery_sqlite_sha256": recovery_sha,
        "recovery_sqlite_bytes": recovery_bytes,
        "recovery_artifacts_verified": True,
        "recovery_artifact_count": recovered_artifacts,
        "recovery_artifact_bytes": recovered_bytes,
        "winner": None,
    }
    write(D / "history/memory-aot-receipt.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    run()
