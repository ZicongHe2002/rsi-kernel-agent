"""Restore source-backed Methods and import preserved Method1 reports into RSI Memory."""

import asyncio
import json
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("src", "knowledge-site", "kernel-memory/kernel-memory/src")]
from mcp_server import build_server
from server import NoteStore

from rsi_kernel_agent.knowledge import KnowledgeClient, extract_method, method_to_dict
from rsi_kernel_agent.memory import MemoryReader
from rsi_kernel_agent.store import ExperimentStore
from rsi_kernel_agent.workflow.tpu_history import check, import_job, restore_sections
from rsi_kernel_agent.workflow.tpu_replay import import_report

KERNELS = ("gqa_fwd", "mla_decode", "mla_fwd")
C = ROOT / ".artifacts/tpu-campaign-20261214"
D = C / "round-05"
W = Path.home() / ".cache/rsi-campaign-20261214"
DB = W / "round-05/memory"
SITE = ROOT / "knowledge-site"


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def database():
    DB.mkdir(exist_ok=True, parents=True)
    return ExperimentStore(DB / "store.sqlite3", DB / "artifacts")


def knowledge(root=SITE / "content"):
    app = build_server(root)
    notes = NoteStore(root)

    async def transport(name, args):
        if name == "create_note":
            return notes.save(args, create=True)
        check(name in ("search", "fetch"), "create-only import")
        result = await app.call_tool(name, args)
        if isinstance(result, dict):
            return result
        if isinstance(result, tuple) and isinstance(result[1], dict):
            return result[1]
        return json.loads(result[0].text)

    return KnowledgeClient(transport)


async def restore(client, root=SITE / "content"):
    async def publish(path, raw):
        if not (root / path).exists():
            await client.call_tool(
                "create_note",
                {
                    "category": str(Path(path).parent),
                    "title": Path(path).stem,
                    "content": raw.decode("utf-8"),
                },
            )
        return await client.fetch_document(path, expected_revision=sha256(raw).hexdigest())

    capture = read(C / "knowledge/source-methods.json") + list(
        read(C / "knowledge-next/methods.json").values()
    )
    inventory = defaultdict(list)
    for k in KERNELS:
        path = f"upstream/{k}.md"
        raw = (C / "knowledge/corpus" / path).read_bytes()
        check(raw == (C / "knowledge-next/corpus" / path).read_bytes(), "conflicting upstream revisions")
        doc = await publish(path, raw)
        for entry in capture:
            if entry["source_refs"][0]["document_id"] != path:
                continue
            method = extract_method(doc, entry["method_name"])
            check(method_to_dict(method) == entry, "archived Method mismatch")
            if method not in inventory[k]:
                await client.save_method(method)
                inventory[k].append(method)
    base = SITE / "manifests/phase3-2026-11-12"
    manifest = read(base / "history-knowledge-import.json")["methods"]
    table = ROOT / "docs/phase3/optimization-methods.md"
    text = (
        "# 历史方法重建记录\n\n依据 docs/phase3/optimization-methods.md 和历史清单重建。仅适用于原实验条件，当前任务效果待验证。\n\n"
        + "\n".join(
            f"- {f.name}  {sha256(f.read_bytes()).hexdigest()}"
            for f in (table, base / "history-experiments.json", base / "history-knowledge-import.json")
        )
        + "\n\n"
        + restore_sections(table.read_text(encoding="utf-8"), [m["method_id"] for m in manifest])
    )
    doc = await publish("RSI/History/phase3-reconstruction-20261215.md", text.encode())
    for m in manifest:
        key = m["method_id"]
        k = (
            "mla_fwd"
            if key.startswith("hist-fwd-")
            else "mla_decode"
            if key.startswith("hist-decode-")
            else "shared"
        )
        method = replace(extract_method(doc, key, workloads=(k,)), method_id=key)
        pin = await client.save_method(method)
        check(pin["id"] == m["id"], "historical id drift")
        inventory[k].append(method)
    index = await client.find_methods()
    check(index["complete"], "incomplete index")
    for group in inventory.values():
        for method in group:
            check(
                method in index["methods"]
                and all(s["availability"] == "available" for s in index["sources"][method.method_id]),
                "Method readback failed",
            )
    write(
        D / "history/methods.json",
        {
            "groups": {k: [method_to_dict(m) for m in g] for k, g in inventory.items()},
            "pins": index["pins"],
            "sources": index["sources"],
            "reconstructed_from": manifest,
        },
    )
    print("Verified Methods", {k: len(v) for k, v in inventory.items()}, flush=True)
    return inventory, index


async def main(n):
    inventory, index = await restore(knowledge())
    store = database()
    history = []
    for i in range(1, n + 1):
        folder = f"round-{i:02}"
        evidence = (C / "verify-1074" if i == 1 else C / folder) / "evidence/report.json"
        if i == 5:
            evidence = import_report(evidence)
        payload = W / folder / ("workdir" if i == 1 else "source/payload")
        refs = {k: [v[0]] for k, v in inventory.items() if k in KERNELS}
        rows = import_job(store, C / folder / "round.json", evidence, payload, refs, index["pins"])
        print(folder, len(rows), "valid", sum(r["ms"] is not None for r in rows), flush=True)
        history.extend(rows)
    views = {}
    for task in sorted({x["binding"]["task_id"] for x in history}):
        snap = store.create_snapshot(task, f"history-{n}-{task}")
        view = MemoryReader(store).open_snapshot(snap["id"])
        views[task] = {
            "id": snap["id"],
            "cards": {
                x: view.status_cards(x)
                for x in sorted(
                    {r["binding"]["context_id"] for r in history if r["binding"]["task_id"] == task}
                )
            },
            "history": view.search_history(),
        }
    write(D / f"history/memory-{n}.json", {"rows": history, "views": views})
    print("Snapshot readback", len(views), Counter(x["job"] for x in history))


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1])))
