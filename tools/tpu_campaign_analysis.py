"""Offline analysis of saved Method1 calls at their exact candidate and workload."""

from tpu_campaign_history import (
    KERNELS,
    D,
    Path,
    W,
    asyncio,
    check,
    database,
    read,
    sha256,
    write,
)

from rsi_kernel_agent.profiler.analyzer import Analyzer
from rsi_kernel_agent.profiler.outputs import publish_result
from rsi_kernel_agent.workflow.design import begin_design_round, route_manifest
from rsi_kernel_agent.workflow.diagnostics import (
    capture_baseline_diagnostic,
    import_compile_attempt,
    read_compile_attempt,
    read_diagnostic,
)


def diagnostic(store, row, origin=None):
    b = row["binding"]
    k = row["kernel"]
    key = "saved-" + b["run_id"]
    attempts = []
    if origin:
        check(origin["run"] == row["original_run"] and str(origin["job"]) == row["job"], "foreign dump")
        dump = W / "round-05/llo" / k
        check(
            {p.name: sha256(p.read_bytes()).hexdigest() for p in dump.iterdir()}
            == {Path(p).name: d for p, d in origin["files"].items()},
            "changed compiler output",
        )
        ctx = {
            "mode": "unknown",
            "compiler": {"jax": None, "jaxlib": None, "libtpu": None, "xla_build": None},
            "target": {"backend": "google_tpu", "topology": None, "mesh": None, "device_kind": None},
            "flags": {
                "XLA_FLAGS": None,
                "LIBTPU_INIT_ARGS": None,
                "codegen_flags": None,
                "JAX_ENABLE_X64": None,
                "JAX_DEFAULT_MATMUL_PRECISION": None,
            },
            "basis": {},
        }
        attempt = import_compile_attempt(
            store,
            {"schema_version": 1, "binding": b, "compile_context": ctx, "hardware_profile": None},
            dump,
            key=key,
        )
        saved = read_compile_attempt(store, attempt.id)
        write(D / "diagnostics" / (k + "-llo.json"), saved)
        print(k, "LLO", saved["analysis"]["status"], flush=True)
        check(saved["analysis"]["status"] == "parsed", str(saved["analysis"].get("reason")))
        attempts.append(attempt.id)
    spec = {
        "schema_version": 1,
        "binding": b,
        "anchor_parent_id": row["anchor"],
        "control_run_ids": [],
        "snapshot_id": store.create_snapshot(b["task_id"], key)["id"],
        "evaluation_id": row["evaluation_id"],
        "profile_ids": [],
        "result_marker_id": None,
        "compile_attempt_ids": attempts,
        "comparison_ids": [],
        "cost_spec": None,
    }
    marker = capture_baseline_diagnostic(store, spec, key=key)
    write(D / "diagnostics" / (key + ".json"), read_diagnostic(store, marker.id))
    return marker


def understanding(k, sid):
    stages = {
        "gqa_fwd": ["resident grouped QK", "causal mask", "normalized PV"],
        "mla_fwd": ["grouped projections", "causal panels", "fixed shift attention"],
        "mla_decode": ["cache update", "streaming QK", "online normalized accumulation"],
    }
    return {
        "strategy_id": sid,
        "stages": stages[k],
        "loops": ["token tiles"],
        "movement": ["KV to on-chip tile"],
        "dependencies": ["normalizer depends on visible tokens"],
        "layout_memory": ["score tile and accumulator"],
        "synchronization": ["compiler schedule requires separate inspection"],
        "edge_cases": ["tail or diagonal tile"],
        "refs": ["source:" + sid],
    }


async def analyze(store, row, marker):
    b, sid, k = row["binding"], row["strategy"], row["kernel"]
    assessment = {
        "status": "hypothesis",
        "reason": "Partial archived compiler pass coverage",
        "hypothesis": "Evaluate tile and state lifetime tradeoffs",
        "refs": [],
    }
    batch = await begin_design_round(
        store,
        None,
        b["task_id"],
        b["context_id"],
        "archive-1074-" + k,
        {sid: assessment},
        parents={sid: b["parent_id"]},
        diagnostics={sid: marker.id},
    )
    manifest = route_manifest(store, batch.id, sid)
    analyzer = Analyzer(manifest, artifacts=store.artifacts)
    analyzer.advance(
        {
            "tool_calls": [
                {
                    "id": "read-llo",
                    "name": "diagnostic",
                    "arguments": {"strategy_id": sid, "section": "summary"},
                }
            ]
        }
    )
    answer = {
        "code_understanding": [understanding(k, sid)],
        "observations": [],
        "hypotheses": [],
        "plans": [],
        "unknowns": ["Static compiler output cannot predict current workload speedup"],
        "outcome": {
            "status": "needs_research",
            "reason": "Re-evaluate tiling on Job 1169 inputs with matched controls",
            "refs": ["diagnostic:" + sid],
        },
    }
    result = analyzer.advance({"final": answer})
    published = publish_result(store, manifest, result, "archive-1074-" + k)
    write(D / "diagnostics" / (k + "-analyzer.json"), {"id": published.id, "result": result})
    print(k, "Analyzer", published.id, flush=True)


async def main():
    store = database()
    rows = read(D / "history/memory-4.json")["rows"]
    origins = read(D / "history/llo-origin.json")
    for k in KERNELS:
        r = next(x for x in rows if x["job"] == "1074" and x["original_run"] == origins[k]["run"])
        await analyze(store, r, diagnostic(store, r, origins[k]))


if __name__ == "__main__":
    asyncio.run(main())
