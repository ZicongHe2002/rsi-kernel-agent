"""Rehearse, verify, submit once, or collect the evidence-bound December Method1 campaign.

The campaign directory holds the versioned runner, raw dumps, client and sealed archive.
Only explicit --submit enables network dispatch. Cold checks never launch a device.
"""

import argparse
import asyncio
import inspect
import json
import subprocess
from dataclasses import asdict
from hashlib import sha256

from tpu_campaign_analysis import main as analyze
from tpu_campaign_history import (
    KERNELS,
    C,
    D,
    W,
    check,
    database,
    knowledge,
    read,
    write,
)
from tpu_campaign_history import main as history
from tpu_campaign_research import cost, numeric, propose, reference, transformed
from tpu_campaign_research import main as research
from tpu_method1 import check_round, execution_order, sha, validate
from tpu_method1 import read as receipt

from rsi_kernel_agent.contracts import ArtifactRef, Decision, canonical_json
from rsi_kernel_agent.workflow.controller import Controller
from rsi_kernel_agent.workflow.llo_results import export_compile_attempt
from rsi_kernel_agent.workflow.research import read_research_draft, read_research_input
from rsi_kernel_agent.workflow.tpu_offline import check_binding

CPU = W.parent / "rsi-cpu-validation-20261211-pk/venv/bin/python"
CLIENT = W.parent / "rsi-tpu-campaign-20261211-client/venv/bin/python"


def run(python, script, *args):
    subprocess.run([python, "-B", D / script, *args], cwd=D, check=True)


async def verify_review():
    store = database()
    index = await knowledge().find_methods()
    check(index["complete"], "incomplete Method index")
    memory = read(D / "history/memory-4.json")
    variants = read(D / "controller-variants.json")
    summary = {}
    for k in KERNELS:
        ticket = read(D / "research" / (k + "-controller.json"))["note"]
        task = "tpu-" + k
        controller = Controller(store, task, None)
        note = store.get(ticket["id"])
        check(asdict(note) == ticket and note.task_id == task, "detached receipt differs")
        payload = note.details
        review = json.loads(store.artifacts.read(ArtifactRef(**payload["review_ref"])))
        check(
            review["inventory"]["method_pins"] == index["pins"]
            and all(v["availability"] == "available" for refs in index["sources"].values() for v in refs),
            "stale sources",
        )
        _, proposed, selected = propose(controller, memory, k)
        check(proposed == payload["inputs"], "history proposal differs from sealed trials")
        write(D / "research" / (k + "-proposals.json"), selected)
        state = controller.status()
        cold = controller.prepare_tpu_batch(
            "round-05-" + k, payload["draft_id"], payload["review_ref"], payload["inputs"]
        )
        check(
            note == cold and controller.status() == state and payload["rows"] == variants[k],
            "batch replay mismatch",
        )
        (attempt,) = [
            v
            for v in store.history(task)
            if isinstance(v, Decision)
            and v.details.get("type") == "llo_compile_attempt.v1"
            and "1074" in v.target_id
        ]
        folder = D / "diagnostics" / k
        if not folder.exists():
            export_compile_attempt(store, attempt.id, folder)
        saved = read(folder / "import.json")
        check(saved == read(D / "diagnostics" / (k + "-llo.json")), "LLO import differs")
        llo = saved["analysis"]
        check(
            llo["status"] == "parsed"
            and sha(folder / "report.html") == llo["html"]["artifact_ref"]["digest"]
            and sha(folder / "summary.json") == llo["summary_ref"]["digest"],
            "LLO export differs",
        )
        result = read(D / "diagnostics" / (k + "-analyzer.json"))
        publication = store.get(result["id"])
        check(
            publication.task_id == task
            and publication.details["type"] == "analysis_result.v1"
            and store.artifacts.read(ArtifactRef(**publication.details["result"]))
            == canonical_json(result["result"]).encode(),
            "Analyzer result differs",
        )
        archive = D / "research"
        draft = read_research_draft(store, payload["draft_id"])
        source, _ = read_research_input(store, draft["input_id"])
        retrieval = json.loads(store.artifacts.read(ArtifactRef(**source["retrieval_ref"])))
        check(
            read(archive / (k + "-reviewed.json")) == {"id": payload["draft_id"], "result": draft["result"]}
            and draft["executable"] is False
            and read(archive / (k + "-search.json")) == retrieval
            and read(archive / (k + "-admission.json"))
            == {"ref": payload["review_ref"], "review": review["classification"]},
            "detached research or retrieval drift",
        )
        math = read(D / "research" / (k + "-math.json"))
        models = [
            cost(k, item["config"], [item["original_config_ref"]["digest"], item["id"]])
            for item in proposed
        ]
        check(
            models == math["models"] and all(m["outputs"]["padding_flops"] == 0 for m in models),
            "cost drift",
        )
        for part, report in math["reports"].items():
            ref = math["review"][part]["report_ref"]
            check(
                store.artifacts.read(ArtifactRef(**ref)) == canonical_json(report).encode(),
                "changed math report",
            )
        numerical = math["reports"]["numerics"]
        for function, name in (
            (reference, "reference"),
            (transformed, "transformed"),
            (numeric, "harness"),
        ):
            check(
                inspect.getsource(function).encode()
                == store.artifacts.read(ArtifactRef(**numerical[name + "_ref"])),
                "differential source changed",
            )
        data = store.artifacts.read(ArtifactRef(**numerical["inputs_ref"]))
        if data.startswith(b"{"):
            parts = json.loads(data)
            data = b"".join(store.artifacts.read(ArtifactRef(**x)) for x in parts["chunks"])
            check(sha256(data).hexdigest() == parts["sha256"], "incomplete differential cases")
        cases, raw = numeric(k)
        check(
            data == raw
            and cases == math["cases"]
            and all(c["passed"] for c in cases)
            and canonical_json(cases).encode() == store.artifacts.read(ArtifactRef(**numerical["log_ref"])),
            "differential inputs or results changed",
        )
        summary[k] = {
            "attempt": attempt.id,
            "analyzer": result["id"],
            "admission": review["classification"]["classification"],
            "coverage": review["classification"]["review"]["coverage"],
            "research": payload["draft_id"],
            "controller": note.id,
            "numerics": len(math["cases"]),
            "cold_replay": True,
            "history_proposal_replayed": True,
            "cost_models_replayed": len(models),
            "knowledge_queries": len(retrieval["requests"]),
            "knowledge_documents": len(retrieval["documents"]),
        }
        print(k, "verified frozen review and stable Controller state", flush=True)
    return summary


def verify_payload(summary):
    store = database()
    plan = receipt(D / "state/plan.json")
    source = W / "round-05/source"
    cfg = read(D / "round.json")
    check(
        read(source / "payload/round.json") == cfg and execution_order(cfg) == plan["execution_sequence"],
        "wrong payload",
    )
    validate(plan, source)
    check(all(check_round(plan, source, D / "preflight").values()), "incomplete CPU admission")
    check(
        all(
            read(D / "fixture-hashes.json") == read(C / f"round-{i:02}/fixture-hashes.json")
            for i in (2, 3, 4)
        ),
        "frozen inputs differ",
    )
    check(
        read(D / "layout/summary.json")
        == {
            "candidates": 18,
            "modules": 24,
            "verified": 24,
            "offline_only": True,
            "failures": [],
            "round_sha256": sha(D / "round.json"),
        },
        "layout audit failed",
    )
    for k in KERNELS:
        note = store.get(summary[k]["controller"])
        parents = {
            p["candidate_id"]: store.get(p["candidate_id"]).identity.source_digest
            for p in note.details["inputs"]
        }
        trials = [c for c in cfg["candidates"] if c["kernel"] == k and not c["baseline"]]
        check_binding(note.details, trials, parents)
    seal = read(D / "state/seal.json")
    archive = D / "state" / (plan["name"] + ".zip")
    check(
        sha(archive) == seal["sha256"] and sha(D / "state/plan.json") == seal["plan_sha256"],
        "package mismatch",
    )
    if (D / "state/submission.json").exists():
        job = read(D / "state/submission.json")
        check(
            job["zip_sha256"] == seal["sha256"]
            and job["plan_sha256"] == seal["plan_sha256"]
            and job["job_id"] == read(D / "state/managed-id.json")["job_id"],
            "wrong receipt",
        )
    write(
        D / "integration.json",
        {
            "components": summary,
            "seal": seal,
            "candidates": len(cfg["candidates"]),
            "calls": len(plan["execution_sequence"]),
            "fixture_files": len(read(D / "fixture-hashes.json")),
        },
    )
    print("Verified source digests, 29 frozen files, 18 CPU checks, 24 modules and sealed ZIP")


async def main(action):
    if action == "insights":
        from tpu_campaign_insights import run as review_latest

        return await review_latest()
    if action in ("prepare", "submit") and not (D / "state/seal.json").exists():
        await history(4)
        await analyze()
        await research()
    summary = await verify_review()
    if action in ("prepare", "submit") and not (D / "state/seal.json").exists():
        if not (D / "plan.json").exists():
            run(CPU, "build.py", "build")
            run(CPU, "flow.py", "--admit")
        run(CPU, "layout.py")
        run(CLIENT, "flow.py", "--prepare")
    if action in ("prepare", "submit") and not (D / "delta-preflight.json").exists():
        run(CLIENT, "transfer_check.py")
    verify_payload(summary)
    if action == "submit":
        run(CLIENT, "flow.py", "--submit")
    if action == "collect":
        run(CLIENT, "watch.py")
        run(CPU, "verify.py", "--audit")
        await history(5)
        from tpu_campaign_results import summarize

        summarize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    for action in ("verify", "prepare", "submit", "collect", "insights"):
        group.add_argument("--" + action, action="store_const", dest="action", const=action)
    asyncio.run(main(parser.parse_args().action or "verify"))
