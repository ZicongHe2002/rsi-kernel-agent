"""Replay the most recent frozen Method1 evidence in a fresh copy of the Store."""

import json
import os
import argparse
import sqlite3
import tempfile
from hashlib import file_digest, sha256
from zipfile import ZIP_DEFLATED, ZipFile

from tpu_campaign_history import (
    KERNELS,
    C,
    ExperimentStore,
    Path,
    W,
    asyncio,
    check,
    knowledge,
    read,
    write,
)

from rsi_kernel_agent.contracts import ArtifactRef, canonical_json
from rsi_kernel_agent.workflow.controller import Controller
from rsi_kernel_agent.web_search import PublicWebSearch
from tpu_structural_verify import verify_web_selection
from rsi_kernel_agent.workflow.research import read_research_draft


def file_hash(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


async def run(*, dry_run=False, web=False):
    rounds = [p for p in C.glob("round-[0-9][0-9]") if (p / "state/submission.json").is_file()]
    D = max(rounds, key=lambda p: int(read(p / "state/submission.json")["job_id"]))
    state = D / "state"
    job = read(state / "submission.json")["job_id"]
    memory = D / f"history/memory-{job}.zip"
    receipt = read(memory.with_name(memory.stem + "-receipt.json"))
    check(
        file_hash(memory) == receipt["sha256"]
        and receipt["verified_restoration"]
        and receipt["job_id"] == job,
        "Bad backup",
    )
    pub = read(state / "publication_manifest.json")
    check(
        pub["publication_complete"]
        and pub["input_zip_sha256"] == read(state / "submission.json")["zip_sha256"]
        and file_hash(state / "audit.zip") == pub["audit_bundle"]["sha256"],
        "Wrong publication",
    )
    web = web or os.environ.get('RSI_WEB_SEARCH_ENABLED') == '1'
    if dry_run:
        check(D.name == 'round-08' and str(job) == '1231', 'Round 9 requires its exact measured parent')
        reports = C / 'round-09-dry-run' / 'research'
    else:
        reports = C / ('web-research' if web else 'research') / str(job)
    reports.mkdir(parents=True, exist_ok=True)
    client = knowledge()
    external = PublicWebSearch() if web else None
    summary = {}
    fixture_root = W / D.name / "source/payload/fixtures"
    hashes = read(D / "fixture-hashes.json")
    check(all(file_hash(fixture_root / p) == h for p, h in hashes.items()), "Frozen inputs changed")
    number = int(D.name.split("-")[-1])
    rows = read(D / f"history/memory-{number}.json")["rows"]
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory(dir=reports) as stage:
        root = Path(tmp)
        out = Path(stage) / "batch"
        out.mkdir()
        with ZipFile(memory) as z:
            for n in z.namelist():
                check((root / n).resolve().is_relative_to(root), "Bad backup member")
                if n.startswith("artifacts/") or n == "store.sqlite3":
                    z.extract(n, root)
        store = ExperimentStore(root / "store.sqlite3", root / "artifacts")
        for kernel in KERNELS:
            print("Researching", kernel, flush=True)
            workload = "tpu-" + kernel + "-" + hashes[kernel + "/fixture.json"]
            ctl = Controller(store, "tpu-" + kernel, None)
            result = await ctl.research_tpu(
                client, rows, workload, state / "audit.zip", fixture_root / kernel / "fixture.json",
                external=external, compositions=dry_run or number >= 9,
            )
            dec = result["decision"]
            check(dec["job_id"] == job, "Stale context")
            if external is not None and dry_run:
                verify_web_selection(result)
            write(out / kernel / "research.json", result)
            for k in ("decision", "search", "analyzer", "options", "cpu"):
                write(out / kernel / (k + ".json"), result[k])
            web_docs = [d for d in result['search']['documents'] if d['channel'] == 'external']
            summary[kernel] = {
                "job": job,
                "web": result['search']['availability'].get('external', 'disabled'),
                "web_urls": [d['url'] for d in web_docs],
                "web_linked_options": sum(bool(o.get('web_evidence')) for o in result['options']),
                "workload": workload,
                "action": dec["action"],
                "parent": dec["parent_run"],
                "calls": len(dec["calls"]),
                "windows": sum(len(a["xplane"]) for a in dec["calls"]),
                "selected": result["selected"],
                "cpu": result["cpu"]["status"],
                "note": result["note"],
                "draft": result["reviewed_draft"],
                "methods": result["coverage"]["method_count"],
                "options": len(result["options"]),
                "cases": sum(len(o["checks"]["cases"]) for o in result["options"]),
                "failures": sum(
                    o["checks"]["failures"] + o["checks"]["rounded_failures"] for o in result["options"]
                ),
                "sha256": file_hash(out / kernel / "research.json"),
            }
            print(kernel, summary[kernel], flush=True)
        backup = out / "research-store.zip"
        with sqlite3.connect(root / "store.sqlite3") as db, sqlite3.connect(root / "sealed.sqlite3") as copy:
            db.backup(copy)
        with ZipFile(backup, "w", compression=ZIP_DEFLATED) as z:
            z.write(root / "sealed.sqlite3", "store.sqlite3")
            for p in sorted((root / "artifacts").rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(root).as_posix())
        with tempfile.TemporaryDirectory() as test_dir:
            tmp_store = Path(test_dir)
            with ZipFile(backup) as z:
                z.extractall(tmp_store)
            restored = ExperimentStore(tmp_store / "store.sqlite3", tmp_store / "artifacts")
            for kernel, entry in summary.items():
                report = read(out / kernel / "research.json")
                note = restored.get(entry["note"])
                check(
                    note.details["draft_id"] == entry["draft"]
                    and note.details["selected"] == entry["selected"],
                    "Wrong decision",
                )
                raw = restored.artifacts.read(ArtifactRef(**note.details["record_ref"]))
                proof = json.loads(raw)
                check(
                    all(proof[k] == report[k] for k in ("cpu", "decision", "options")), "Store payload drift"
                )
                check(
                    read_research_draft(restored, entry["draft"])["result"] == report["analyzer"],
                    "Invalid draft replay",
                )
        write(
            out / "summary.json",
            {
                "kernels": summary,
                "verified_restoration": True,
                "fixture_count": len(hashes),
                "memory_sha256": receipt["sha256"],
                "sealed_sha256": file_hash(backup),
                "executable": False,
                "winner_confirmed": False,
            },
        )

        version = sha256(canonical_json(summary).encode()).hexdigest()[:16]
        final = reports / version
        if not final.exists():
            out.rename(final)
        else:
            check(
                read(final / "summary.json")["kernels"] == summary
                and all(file_hash(final / k / "research.json") == summary[k]["sha256"] for k in KERNELS)
                and file_hash(final / "research-store.zip") == read(final / "summary.json")["sealed_sha256"],
                "Changed prior report",
            )
        pointer = Path(stage) / "latest.json"
        write(pointer, {"version": version, "summary": version + "/summary.json"})
        pointer.replace(reports / "latest.json")
        print("Published verified research", final, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--web', action='store_true', help='Search public mechanism queries and seal the results')
    parser.add_argument('--round-09-dry-run', action='store_true', help='Isolated review of combined rewrites')
    args = parser.parse_args()
    asyncio.run(run(dry_run=args.round_09_dry_run, web=args.web))
