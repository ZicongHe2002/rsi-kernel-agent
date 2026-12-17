"""Host-reviewed, reproducible campaign decisions for the three frozen workloads."""

import asyncio
import copy
import inspect
import io
import json
from dataclasses import asdict

import numpy as np
from tpu_campaign_analysis import diagnostic, understanding
from tpu_campaign_history import (
    KERNELS,
    D,
    MemoryReader,
    W,
    check,
    database,
    knowledge,
    read,
    sha256,
    write,
)

from rsi_kernel_agent.contracts import ArtifactRef, canonical_json
from rsi_kernel_agent.discovery import (
    build_review_inventory,
    classify_method,
    expand_review_inventory,
)
from rsi_kernel_agent.knowledge import extract_method
from rsi_kernel_agent.profiler.analyzer import Analyzer
from rsi_kernel_agent.profiler.models import calculate
from rsi_kernel_agent.profiler.research import digest
from rsi_kernel_agent.workflow import research as api
from rsi_kernel_agent.workflow.controller import Controller

OUT = D / "research"
# Mechanism hypotheses remain host-reviewed. Trial IDs and tiling deltas come from Memory.
HYPOTHESES = {
    "gqa_fwd": (
        "Explicit geometry and numeric K-stage merging",
        "O=softmax(causal(QK^T/sqrt(d)))V",
        "Apply triangular mask only to the last Q-wide diagonal, compare merged K stages",
        "Within a square-ending panel every prefix key precedes every query. Only the diagonal suffix needs the triangular predicate. Partitioning keys preserves the normalized weighted sum.",
    ),
    "mla_decode": (
        "Non-paged signoff implementation",
        "O=softmax(QK[:length]^T*scale)V[:length]",
        "Double streaming key tile at fixed cache layout, alias and length mask",
        "For disjoint key sets merge local maxima using m=max(m1,m2), then scale both denominator and weighted sum by exp(mi-m). Their ratio equals the dense softmax. Ignore empty sets.",
    ),
    "mla_fwd": (
        "Grouped projection",
        "Q=Xq Wq, KV=Xkv Wkv, O=causal_attention(Q,KV)",
        "Regroup projection rank sums at fixed triangular attention geometry",
        "Partition the latent dimension into disjoint rank tiles. Each product contributes once before the BF16 cast. This preserves each real dot product and leaves the causal operator unchanged.",
    ),
}


# fmt: off
# ruff: disable[C408]
# The three functions below are preserved byte for byte for their archived source hashes.
def reference(k,x,y,n):
    if k == "mla_fwd":
        return x.astype(np.float64) @ y.astype(np.float64)
    s = x[:,:n].astype(np.float64)
    if k == "gqa_fwd":
        s = np.where(np.arange(n)[None,:] <= np.arange(len(s))[:,None]+n-len(s),s,-np.inf)
    p = np.exp(s-np.max(s,axis=1,keepdims=True))
    return (p/p.sum(axis=1,keepdims=True)) @ y[:n].astype(np.float64)


def transformed(k,x,y,n,tile):
    if k == "mla_fwd":
        return sum(x[:,i:i+tile] @ y[i:i+tile] for i in range(0,n,tile))
    m = np.full((len(x),1),-np.inf,np.float32)
    denom = np.zeros_like(m)
    acc = np.zeros((len(x),y.shape[1]),np.float32)
    for i in range(0,n,tile):
        stop = min(n,i+tile)
        s = x[:,i:stop].copy()
        if k == "gqa_fwd":
            for j in range(len(s)):
                s[j,max(0,n-len(s)+j+1-i):] = -np.inf
        new = np.maximum(m,s.max(axis=1,keepdims=True))
        scale = np.exp(m-new)
        p = np.exp(s-new)
        acc = acc*scale+p@y[i:stop]
        denom = denom*scale+p.sum(axis=1,keepdims=True)
        m = new
    return acc/denom


def numeric(k):
    rng = np.random.default_rng(0)
    cases, data = [], {}
    sizes, tiles = {"gqa_fwd":([128,256,512,1024],[256,512,1024]),
        "mla_decode":([1,2047,2048,2049,4095,4096,4097,8193,16384],[2048,4096,8192]),
        "mla_fwd":([512,1536],[256,512,768])}[k]
    for n in sizes:
        for sign in (0,1):
            x = rng.standard_normal((8,n)).astype(np.float32)*(0.03 if k=="mla_fwd" else 5)
            y = rng.standard_normal((n,8)).astype(np.float32)
            if sign: x[:,::2] = 0
            data[f"x{n}_{sign}"] = x
            data[f"y{n}_{sign}"] = y
            target = reference(k,x,y,n)
            for t in tiles:
                if k == "mla_fwd" and n%t: continue
                out = transformed(k,x,y,n,t)
                cases.append(dict(n=n,zeros=sign,tile=t,max_abs=float(np.max(np.abs(out-target))),
                                  passed=bool(np.allclose(out,target,rtol=1e-4,atol=1e-4))))
    buf = io.BytesIO()
    np.savez(buf,**data)
    return cases,buf.getvalue()


# ruff: enable[C408]
# fmt: on
def cost(k, config, refs):
    t, s = config["tiling"], config["shape"]
    if k == "gqa_fwd":
        dims = (
            1024,
            1024,
            256,
            t["q_compute_tile"],
            t["kv_compute_tile"] * t["kv_compute_merge_tile"],
            256,
        )
    elif k == "mla_decode":
        dims = (16, s["seq_len"], 576, 16, t["block_size"], 576)
    else:
        dims = (1024, 128, s["q_latent_dim"], 1024, 128, t["block_rq"])
    check(all(a % b == 0 for a, b in zip(dims[:3], dims[3:])), "tail risk")
    return calculate(
        "tile",
        dict(zip(("m", "n", "k", "tile_m", "tile_n", "tile_k"), dims), dtype_bytes=2),
        evidence_refs=refs,
        assumptions=[
            "Per-head dense contraction proxy only. Excludes triangular pruning, cache updates, scratch, scheduling and hardware rates."
        ],
    )


def make_review(store, plan, k, models):
    def put(x):
        return asdict(store.artifacts.put(x if isinstance(x, bytes) else canonical_json(x).encode()))

    cases, raw = numeric(k)
    check(all(x["passed"] for x in cases), "numeric disagreement")
    study = plan["research"]
    h = study["hypothesis_digest"]
    domain = study["domain"]
    reviewer = "RSI host algebra and differential checks, 2026-12-15"
    precision = (
        "Reduced operator FP64 dense reference vs FP32 tiled, full BF16 kernel requires separate preflight"
    )
    reports = {
        "derivation": {
            "reviewer": reviewer,
            "domain": domain,
            "assumptions": study["assumptions"],
            "reasoning": study["derivation"],
            "counterexamples": ["Out of scope: nonfinite inputs or empty visible row"],
        },
        "numerics": {
            "schema_version": 1,
            "domain": domain,
            "precision": precision,
            "seed": 0,
            "cases": len(cases),
            "failures": 0,
            "max_abs_error": max(c["max_abs"] for c in cases),
            "atol": 1e-4,
            "rtol": 1e-4,
            "exit_code": 0,
            "reference_ref": put(inspect.getsource(reference).encode()),
            "transformed_ref": put(inspect.getsource(transformed).encode()),
            "harness_ref": put(inspect.getsource(numeric).encode()),
            "inputs_ref": put(raw)
            if len(raw) <= 4 * 1024**2
            else put(
                {
                    "format": "npz-chunks",
                    "sha256": sha256(raw).hexdigest(),
                    "chunks": [put(raw[i : i + 1048576]) for i in range(0, len(raw), 1048576)],
                }
            ),
            "log_ref": put(cases),
            "independence": "Direct dense reference and explicit tiled reduction use separate implementations",
        },
        "finite_precision": {
            "reviewer": reviewer,
            "precision": precision,
            "domain": domain,
            "risks": [
                "Accumulation order and BF16 projection rounding, no full kernel equivalence implied"
            ],
            "result_ref": put(cases),
        },
        "cost": {
            "scope": "Single dense contraction proxy, A vs C",
            "original": models[0],
            "transformed": models[2],
        },
    }
    review = {"schema_version": 1, "hypothesis_digest": h}
    for key, status in zip(
        reports, ["reviewed_under_assumptions", "passed", "checked_in_declared_domain", "modeled"]
    ):
        report = reports[key]
        report["hypothesis_digest"] = h
        if key != "cost":
            report["status"] = status
        review[key] = {"status": status, "report_ref": put(report)}
    write(
        OUT / (k + "-math.json"), {"review": review, "reports": reports, "cases": cases, "models": models}
    )
    return review


def propose(ctl, memory, k):
    rows = [x for x in memory["rows"] if x["job"] == "1169" and x["kernel"] == k]
    proposal = ctl.propose_tpu_trials("job-1169-" + k, rows)
    control, challenger, delta = (proposal[key] for key in ("control", "challenger", "delta"))
    row, other = (next(r for r in rows if r["original_id"] == cid) for cid in (control, challenger))
    tiles = next(t["config"]["tiling"] for t in proposal["trials"] if t["id"] == challenger)
    if k == "gqa_fwd":
        new = challenger + "-merge" + str(delta["kv_compute_merge_tile"])
    elif k == "mla_decode":
        new = challenger.replace(f"-b{tiles['block_size']}-", f"-b{delta['block_size']}-")
    else:
        new = f"{control}-rq{delta['block_rq']}-rkv{tiles['block_rkv']}"
    check(new not in {x["original_id"] for x in rows}, "exploration ID collision")
    inputs = []
    for r, cid in zip([row, other, other], [control, challenger, new], strict=True):
        src = r["binding"]
        cfg = json.loads(ctl.store.artifacts.read(ArtifactRef(**src["config_ref"])))
        if cid == new:
            cfg["tiling"].update(delta)
        inputs.append(
            {
                "id": cid,
                "origin": r["original_id"],
                "candidate_id": src["candidate_id"],
                "config": cfg,
                "original_config_ref": src["config_ref"],
            }
        )
    return row, inputs, dict(proposal, exploration=new)


async def run(store, client, index, memory, k):
    heading, expression, change, derivation = HYPOTHESES[k]
    key = "round-05-" + k
    ctl = Controller(store, "tpu-" + k, None)
    row, inputs, proposal_evidence = propose(ctl, memory, k)
    write(OUT / (k + "-proposals.json"), proposal_evidence)
    b = row["binding"]
    sid, task = row["strategy"], b["task_id"]
    marker = diagnostic(store, row)
    snap = store.create_snapshot(task, key)["id"]
    analysis = {
        "schema_version": 2,
        "request_id": key,
        "task_id": task,
        "workload_id": b["workload_id"],
        "strategies": [
            {
                "strategy_id": sid,
                "parent_id": b["parent_id"],
                "context_id": b["context_id"],
                "snapshot_id": snap,
                "run_id": b["run_id"],
                "source_artifact": b["source_ref"],
                "config_artifact": b["config_ref"],
                "profile_ids": [],
                "benchmark_ids": [row["evaluation_id"]],
            }
        ],
        "knowledge": [],
        "environment": {
            "design_round_id": "round-05",
            "design_batch_id": key,
            "baseline_diagnostic": {"schema_version": 1, "bundle_id": marker.id},
        },
        "tool_versions": {"route_progress": "1", "baseline_diagnostic": "1"},
    }
    fpath = W / "round-04/source/payload/fixtures" / k / "fixture.json"
    check(
        sha256(fpath.read_bytes()).hexdigest() == store.get(b["workload_id"]).spec["fixture_sha256"],
        "fixture drift",
    )
    fixture = read(fpath)

    def descriptors(x):
        return [
            {"name": y["file"].split(".")[0], "shape": y["shape"], "dtype": y["dtype"]}
            for y in x.get("items", [x])
        ]

    problem = {
        "expression": expression,
        "domain": ["Reduced finite operator, nonempty visible tokens, complete projection tiles"],
        "assumptions": [
            "Exact real arithmetic for algebra. Compare FP32 against FP64 separately. Frozen BF16 inputs for preflight."
        ],
        "inputs": descriptors(fixture["inputs"]),
        "outputs": descriptors(fixture["reference"]),
    }
    spec = {
        "schema_version": 1,
        "analysis_request": analysis,
        "case_id": "frozen",
        "problem": problem,
        "search_requests": [
            {"request_id": "mechanism", "query": heading, "purpose": "mechanism", "target": None},
            {"request_id": "kernel", "query": k, "purpose": "mechanism", "target": None},
        ],
        "catalog": {"schema_version": 1, "entries": []},
        "max_reads": 10,
    }
    initial = await api.prepare_research(store, client, spec, key=key)
    payload, _ = api.read_research_input(store, initial.id)
    retrieval = json.loads(store.artifacts.read(ArtifactRef(**payload["retrieval_ref"])))
    write(OUT / (k + "-search.json"), retrieval)
    doc = next(d for d in retrieval["documents"] if d["id"] == "upstream/" + k + ".md")
    method = extract_method(
        await client.fetch_document(doc["id"], expected_revision=doc["revision"]), heading
    )
    view = MemoryReader(store).open_snapshot(memory["views"][task]["id"])
    inventory = build_review_inventory(store, view, b["context_id"], index)
    code = [x for x in inventory["references"] if x.startswith("source:")]
    inventory = expand_review_inventory(store, inventory, code)
    plans = [x for x in inventory["references"] if x.startswith("plan:")]
    request = {
        "inventory_digest": inventory["digest"],
        "closest_method_id": method.method_id,
        "mechanism_difference": change
        + ". Prior implementation retained. Only tiling and replication vary.",
        "structural_change": "parameter",
        "code_refs": code,
        "plan_refs": plans,
        "global_relation": "same",
        "task_relation": "tried",
        "route_action": "reuse",
        "strategy_id": sid,
        "reviewed_strategy_ids": [sid],
        "reviewed_method_ids": sorted(inventory["methods"]),
        "lineage": None,
        "coverage_rationale": [{"strategy_id": sid, "mechanism_difference": change, "refs": code + plans}],
    }
    review = await classify_method(client, method, request, inventory=inventory)
    check(review["review"]["coverage"]["complete"], str(review["classification"]["limitations"]))
    ref = asdict(
        store.artifacts.put(
            canonical_json({"classification": review, "inventory": inventory, "request": request}).encode()
        )
    )
    write(OUT / (k + "-admission.json"), {"review": review, "ref": ref})
    models = [cost(k, x["config"], [x["original_config_ref"]["digest"], x["id"]]) for x in inputs]
    check(all(m["outputs"]["padding_flops"] == 0 for m in models), "padded cost exceeds budget")
    manifest = api.research_manifest(store, initial.id)
    citations = [
        name
        for name, v in manifest.to_dict()["references"].items()
        if v["kind"] == "ResearchSource" and doc["id"] in str(v)
    ]
    check(citations, "Missing source citation")
    refs = ["source:" + sid, *citations]
    plan = {
        "id": "paired",
        "strategy_id": sid,
        "parent_id": b["parent_id"],
        "mechanism": heading,
        "modification": change,
        "refs": refs,
        "observation_ids": [],
        "calculation_ids": [],
        "tradeoffs": ["Larger live tiles versus fewer loop iterations"],
        "risks": ["memory pressure, BF16 rounding"],
        "unknowns": ["Throughput on target"],
        "variants": [i["id"] for i in inputs],
        "validation": {
            "correctness": ["CPU full input and TPU reference"],
            "performance": ["Repeated A B C B A with baseline brackets"],
        },
    }
    study = {
        "route_kind": "implementation",
        "origin": "mixed",
        "original": expression,
        "transformed": change,
        "domain": problem["domain"],
        "assumptions": problem["assumptions"],
        "derivation": derivation,
        "source_refs": citations,
        "review_id": None,
    }
    proposal = {
        "code_understanding": [understanding(k, sid)],
        "observations": [],
        "hypotheses": [
            {
                "id": "tile",
                "strategy_id": sid,
                "text": change,
                "refs": refs,
                "alternatives": ["Register pressure may rise"],
            }
        ],
        "plans": [plan],
        "research": {"paired": study},
        "unknowns": ["Device timing requires execution"],
    }
    result = Analyzer(manifest, artifacts=store.artifacts).advance({"final": copy.deepcopy(proposal)})
    first = api.seal_research(store, initial.id, result, key=key + "-draft")
    math = make_review(store, result["plan_set"]["plans"][0], k, models)
    revised = api.revise_research(store, initial.id, first.id, [math], key=key + "-revised")
    study["review_id"] = digest(math)
    manifest = api.research_manifest(store, revised.id)
    answer = Analyzer(manifest, artifacts=store.artifacts).advance({"final": proposal})
    final = api.seal_research(store, revised.id, answer, key=key + "-reviewed")
    write(OUT / (k + "-reviewed.json"), {"id": final.id, "result": answer})
    note = ctl.prepare_tpu_batch(key, final.id, ref, inputs)
    state = ctl.status()
    check(
        ctl.prepare_tpu_batch(key, final.id, ref, inputs) == note and ctl.status() == state,
        "unstable resume",
    )
    write(OUT / (k + "-controller.json"), {"state": state, "note": asdict(note)})
    print(k, len(doc["content"]), review["classification"]["route_action"], final.id, note.id, flush=True)
    return note.details["rows"]


async def main():
    store, client = database(), knowledge()
    index = await client.find_methods()
    memory = read(D / "history/memory-4.json")
    rows = {k: await run(store, client, index, memory, k) for k in KERNELS}
    write(D / "controller-variants.json", rows)


if __name__ == "__main__":
    asyncio.run(main())
