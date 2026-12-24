"""Evidence-driven offline Method1 research, isolated from dispatch and promotion."""

import inspect
import json
from dataclasses import asdict
from hashlib import sha256

from ..contracts import ArtifactRef, Decision, Evidence, ProfileBundle, canonical_json
from ..discovery import archive_source, build_review_inventory, expand_review_inventory
from ..knowledge import extract_method
from ..memory import MemoryReader
from ..profiler import attention
from ..profiler.analyzer import Analyzer
from ..profiler.research import digest
from . import research as api
from .diagnostics import capture_baseline_diagnostic
from .tpu_compiler import load_audit
from .tpu_discovery import COMPOSITIONS, explore, review_option, source_features, web_evidence
from .tpu_history import check

# Capture all three source texts while the module and its code objects agree.
_MATH_SOURCE = inspect.getsource(attention)
_REFERENCE_SOURCE = inspect.getsource(attention.reference)
_TRANSFORM_SOURCE = inspect.getsource(attention.transformed)


def select(plans, choices):
    """Only recommend what survived review. No automatic admission or best mutation."""
    statuses = {p["id"]: p["status"] for p in plans}
    for c in choices:
        if (
            statuses.get(c["id"]) == "research_design_reviewed"
            and not c.get("measured_jobs")
            and c.get("template_available", True)
            and c["match"] == "unmatched"
            and c["derivation"]["valid"]
            and c["admission"]["review"]["coverage"]["complete"]
        ):
            return c["id"]
    return None


def full_check(selected, options, arm, directory):
    if selected is None:
        return None, {"status": "no_reviewed_option"}
    from ..profiler import attention_cpu

    ops = next(o["ops"] for o in options if o["id"] == selected)
    receipt = attention_cpu.check_frozen(directory, arm, ops)
    receipt["implementation_sha256"] = sha256(inspect.getsource(attention_cpu).encode()).hexdigest()
    return selected if receipt["status"] == "passed" else None, receipt


def _capture(store, row, key, decision, artifacts, arm, fixture):
    b = row["binding"]
    sid = row["strategy"]
    run = b["run_id"]
    task = b["task_id"]
    # The profile contains only this run's HLO. Other arms are not evidence of this run.
    ev = Evidence(
        "hlo-" + key,
        run,
        "compiler_estimated",
        "available",
        "completed",
        "supported",
        dict(arm["hlo"], llo=arm["llo"]) if arm.get("llo") else arm["hlo"],
        artifacts=tuple(artifacts),
        source={
            "provenance": "saved",
            "job_id": row["job"],
            "run_id": arm["run"],
            "audit_sha256": decision["audit_sha256"],
            "report_sha256": decision["report_sha256"],
        },
    )
    bundle = ProfileBundle("profile-" + key, run, (ev.id,), "available")
    for item in (ev, bundle):
        store.append(item, item.id)
    snap = store.create_snapshot(task, key + "-diagnostic")["id"]
    diagnostic = capture_baseline_diagnostic(
        store,
        {
            "schema_version": 1,
            "binding": b,
            "anchor_parent_id": row["anchor"],
            "control_run_ids": [],
            "snapshot_id": snap,
            "evaluation_id": row["evaluation_id"],
            "profile_ids": [bundle.id],
            "result_marker_id": None,
            "compile_attempt_ids": [row["compile_attempt_id"]] if row.get("compile_attempt_id") else [],
            "comparison_ids": [],
            "cost_spec": None,
        },
        key=key,
    )
    snapshot = store.create_snapshot(task, key + "-research")["id"]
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
                "snapshot_id": snapshot,
                "run_id": run,
                "source_artifact": b["source_ref"],
                "config_artifact": b["config_ref"],
                "profile_ids": [bundle.id],
                "benchmark_ids": [row["evaluation_id"]],
            }
        ],
        "knowledge": [],
        "environment": {
            "design_round_id": b["context_id"],
            "design_batch_id": key,
            "baseline_diagnostic": {"schema_version": 1, "bundle_id": diagnostic.id},
        },
        "tool_versions": {"route_progress": "1", "baseline_diagnostic": "1"},
    }

    def describe(v):
        return [
            {"name": a["file"].split(".")[0], "shape": a["shape"], "dtype": a["dtype"]}
            for a in v.get("items", [v])
        ]

    problem = {
        "expression": "O_j = sum(i in visible, exp(s_i-m)*V_ij) / sum(i in visible, exp(s_i-m)), s_i=scale*dot(q,k_i)",
        "domain": ["Finite row scores and values, nonempty visible prefix, common finite shift"],
        "assumptions": [
            "Real arithmetic, fixed inputs, unchanged cache update and causal predicate. Reduced FP32 checks only."
        ],
        "inputs": describe(fixture["inputs"]),
        "outputs": describe(fixture["reference"]),
    }
    signals = [row["kernel"], "attention"]
    if arm["hlo"]["copies"]:
        signals.append("layout")
    if decision["reversals"]:
        signals.append("pipeline")
    if arm["config"]["kernel"] != "mla_decode":
        signals.append("causal")
    spec = {
        "schema_version": 1,
        "analysis_request": analysis,
        "case_id": "frozen",
        "problem": problem,
        "search_requests": [
            {"request_id": "signal-" + str(i), "query": q, "purpose": "mechanism", "target": None}
            for i, q in enumerate(signals)
        ],
        "catalog": {"schema_version": 1, "entries": []},
        "max_reads": 12,
    }
    return spec, snapshot, "evidence:" + ev.id


def _review(store, plan, c):
    def put(x):
        return asdict(store.artifacts.put(canonical_json(x).encode()))

    h = plan["research"]["hypothesis_digest"]
    domain = plan["research"]["domain"]
    alg = c["derivation"]
    num = attention.differential(c["ops"])
    passed = num["failures"] == 0 and num["negative_controls"] > 0
    precision = num["rounded_failures"] == 0 and passed
    evaluator = "attention.v1 bounded checker"
    derivation = {
        "reviewer": evaluator,
        "status": "reviewed_under_assumptions" if alg["valid"] else "refuted",
        "domain": domain,
        "assumptions": plan["research"]["assumptions"],
        "reasoning": canonical_json(alg),
        "counterexamples": alg.get("exclusions", [str(alg)]),
    }
    numeric = {
        "schema_version": 1,
        "domain": domain,
        "precision": "BF16 inputs, FP32 arithmetic vs dense FP64",
        "seed": num["seed"],
        "cases": len(num["cases"]),
        "failures": num["failures"],
        "max_abs_error": num["max_abs_error"],
        "atol": num["atol"],
        "rtol": 0.0,
        "exit_code": 0 if passed else 1,
        "status": "passed" if passed else "failed",
        "reference_ref": put(_REFERENCE_SOURCE),
        "transformed_ref": put(_TRANSFORM_SOURCE),
        "harness_ref": put(_MATH_SOURCE),
        "inputs_ref": put({"ops": c["ops"], "seed": num["seed"]}),
        "log_ref": put(num),
        "independence": "Dense math.fsum oracle and partitioned scalar interpreter. Denominator mutation must be detected.",
    }
    finite = {
        "reviewer": evaluator,
        "precision": "BF16-rounded probabilities on reduced rows only",
        "domain": domain,
        "status": "checked_in_declared_domain" if precision else "failed",
        "risks": c["risks"] + ["Does not cover full TPU rounding or cache writes"],
        "result_ref": put(num),
    }
    cost = {
        "scope": "Full attention logical counts, full-length cache upper bound, no predicted latency",
        "original": c["original"],
        "transformed": c["transformed"],
    }
    review = {"schema_version": 1, "hypothesis_digest": h}
    for k, r in [
        ("derivation", derivation),
        ("numerics", numeric),
        ("finite_precision", finite),
        ("cost", cost),
    ]:
        review[k] = {"status": r.get("status", "modeled"), "report_ref": put(dict(r, hypothesis_digest=h))}
    c["checks"] = num
    c["review"] = review
    return review


def _analyze(store, manifest, row, arm, choices, hlo_ref, problem, source_key, decision, reviews=None):
    """Derive Analyzer observations from verified values. Never infer a measured stall from HLO."""
    sid = row["strategy"]
    source = "source:" + sid
    hlo = arm["hlo"]
    timing = "evidence:" + store.get(row["evaluation_id"]).evidence_ids[0]
    refs = [source, source_key, hlo_ref, timing]
    observations = []
    for name, ref, path, value in [
        ("latency", timing, ["value"], row["ms"]),
        ("calls", hlo_ref, ["value", "calls"], hlo["calls"]),
        ("copies", hlo_ref, ["value", "copies"], hlo["copies"]),
        ("allocation", hlo_ref, ["value", "scoped_bytes"], hlo["scoped_bytes"]),
    ]:
        if value is not None:
            observations.append(
                {
                    "id": name,
                    "strategy_id": sid,
                    "category": "compiler_estimate" if ref == hlo_ref else "observed_fact",
                    "text": f"{name} = {value}",
                    "refs": [ref],
                    "predicate": {"ref": ref, "path": path, "value": value},
                }
            )
    if arm.get("llo"):
        observations.append(dict(id="static-listing",strategy_id=sid,category="compiler_estimate",
            text="LLOscope static listings " + canonical_json(arm["llo"]), refs=[hlo_ref],
            predicate=dict(ref=hlo_ref,path=["value","llo"],value=arm["llo"])))
    code = {
        "strategy_id": sid,
        "stages": hlo["calls"],
        "loops": [str(arm["config"]["tiling"])],
        "movement": [f"Direct argument copies {hlo['copies']}, cache alias {hlo['alias']}"],
        "dependencies": [
            "Dot, masked weights and normalization. Source lines " + canonical_json(arm["features"]["sites"])
        ],
        "layout_memory": [f"Largest reported space 1 region in bytes {hlo['scoped_bytes']}"],
        "synchronization": ["Schedule and stalls unknown from public HLO"],
        "edge_cases": ["Zero visible tokens excluded", "Partial tile"],
        "refs": refs,
    }
    proposal = {
        "code_understanding": [code],
        "observations": observations,
        "hypotheses": [],
        "plans": [],
        "research": {},
        "unknowns": ["Instruction-level schedule and hardware benefit require new evidence"],
    }
    for c in choices:
        pid = c["id"]
        study = c["derivation"]
        web_refs = [e['ref'] for e in c.get('web_evidence', [])]
        plan_refs = refs + web_refs
        proposal["hypotheses"].append(
            {
                "id": "why-" + pid,
                "strategy_id": sid,
                "text": c["modification"],
                "refs": plan_refs,
                "alternatives": c["risks"],
            }
        )
        proposal["plans"].append(
            {
                "id": pid,
                "strategy_id": sid,
                "parent_id": row["binding"]["parent_id"],
                "mechanism": c["mechanism"],
                "modification": c["modification"],
                "refs": plan_refs,
                "observation_ids": [o["id"] for o in observations],
                "calculation_ids": ["original", "cost-" + pid],
                "tradeoffs": [canonical_json(c["delta"])],
                "risks": c["risks"],
                "unknowns": ["Hardware scheduling, full input accuracy"],
                "variants": [c["signature"]],
                "validation": {
                    "correctness": ["Frozen input CPU and TPU reference, bytewise cache where applicable"],
                    "performance": [decision["action"], "Bracketed independent retests at fixed YAML"],
                },
            }
        )
        proposal["research"][pid] = {
            "route_kind": "algorithm",
            "origin": "mixed",
            "original": problem["expression"],
            "transformed": c["modification"],
            "domain": problem["domain"],
            "assumptions": problem["assumptions"],
            "derivation": " ".join(study["steps"]) + " " + study["normal_form"],
            "source_refs": [source_key, *web_refs],
            "review_id": None if reviews is None else digest(reviews[pid]),
        }
    agent = Analyzer(manifest, artifacts=store.artifacts)
    models = {"original": choices[0]["original"], **{"cost-" + c["id"]: c["transformed"] for c in choices}}
    agent.advance(
        {
            "tool_calls": [
                {
                    "id": k,
                    "name": "calculate",
                    "arguments": {
                        "model": m["model"],
                        "inputs": m["inputs"],
                        "evidence_refs": [source, "config:" + sid, hlo_ref],
                        "assumptions": [],
                    },
                }
                for k, m in models.items()
            ]
        }
    )
    check(
        all(agent.calculations[k]["outputs"] == m["outputs"] for k, m in models.items()),
        "Analyzer model drift",
    )
    return agent.advance({"final": proposal})


def public_queries(kernel):
    # Don't export local notes, code, shapes, hashes, job names or free-form signal text.
    paper_query = {
        'gqa_fwd': 'grouped query attention inference cost',
        'mla_decode': 'multi head latent attention decoding',
        'mla_fwd': 'FlashAttention causal attention',
    }[kernel]
    return {'signal-0': 'JAX Pallas TPU matrix multiplication pipelining details',
            'signal-1': paper_query}


async def research_tpu(controller, client, rows, workload_id, audit_path, fixture_path, *,
                       external=None, compositions=False):
    check(inspect.getsource(attention) == _MATH_SOURCE, "Research source changed after import")
    store = controller.store
    row, decision, artifacts = load_audit(controller, rows, workload_id, audit_path)
    arm = next(a for a in decision["calls"] if a["run"] == decision["parent_run"])
    b = row["binding"]
    kernel = row["kernel"]
    raw = fixture_path.read_bytes()
    check(sha256(raw).hexdigest() == store.get(workload_id).spec["fixture_sha256"], "Wrong frozen fixture")
    source = store.artifacts.read(ArtifactRef(**b["source_ref"])).decode("utf-8-sig")
    arm["features"] = source_features(source, arm["config"])
    index = await client.find_methods()
    key = "structural-" + b["context_id"] + "-" + digest([decision, index["pins"], _MATH_SOURCE])[:16]
    if external is not None or compositions:
        public = public_queries(kernel) if external is not None else {}
        key += '-' + digest([public, COMPOSITIONS if compositions else {}, 'scoped-web-v1'])[:12]
    spec, snapshot, hlo_ref = _capture(store, row, key, decision, artifacts, arm, json.loads(raw))
    if external is not None:
        spec['web_queries'] = public
        spec['max_reads'] = 100  # Allow the configured public search budget while retaining bounded reads.
    initial = await api.prepare_research(store, client, spec, key=key, external=external)
    _, retrieval = api.read_research_input(store, initial.id)
    manifest = api.research_manifest(store, initial.id)
    view = MemoryReader(store).open_snapshot(snapshot)
    inv = build_review_inventory(store, view, b["context_id"], index)
    inv = expand_review_inventory(
        store, inv, [k for k, v in inv["references"].items() if v["kind"] == "Source"]
    )
    sources = [(k, v["content"]) for k, v in inv["references"].items() if v["kind"] == "Source" and v["read"]]
    # Re-extract indexed sections only from complete, newly retrieved documents at pinned revisions.
    web_docs = {}
    web_archives = {}
    extracted = {}
    keys = {}
    for k, v in manifest.to_dict()["references"].items():
        if v["kind"] != "ResearchSource":
            continue
        doc = v["value"]["document"]
        sources.append((doc["id"], doc["content"]))
        if doc['channel'] == 'external':
            web_docs[k] = doc
            if not web_evidence(list(attention.RULES), {k: doc}):
                continue
            archived = await archive_source(client, doc)
            local = await client.fetch_document(archived.id, expected_revision=archived.revision)
            check(local.content.endswith("\n\n" + doc["content"]), "Archived text differs")
            # Use the local read-back for the same round's overlap and evidence checks.
            text = local.content[-len(doc["content"]):]
            sources[-1] = (local.id, text)
            web_docs[k] = dict(doc, content=text)
            web_archives[k] = {
                "id": archived.id,
                "revision": archived.revision,
                "url": doc["url"],
                "content_sha256": doc["content_sha256"],
            }
            continue
        pins = [
            (mid, s)
            for mid, m in inv["methods"].items()
            for s in m["source_refs"]
            if s["document_id"] == doc["id"]
            and s["revision"] == doc["revision"]
            and s["locator"].startswith("heading:")
            and kernel in doc["id"]
        ]
        if not pins:
            continue
        current = await client.fetch_document(doc["id"], expected_revision=doc["revision"])
        for mid, s in pins:
            method = extract_method(current, s["locator"].removeprefix("heading:"))
            check(method.source_refs[0].excerpt == s["excerpt"], "Source extraction drift")
            extracted[mid] = method
            keys[mid] = k
    check(extracted, "No pinned method source retrieved for workload")
    if decision["llo_analyzed"]:
        prior = {}
        for item in store.history(controller.task_id):
            if not isinstance(item, Decision) or item.details.get("type") != "method1.feedback.v2":
                continue
            info = item.details
            ctx = store.get(info["context_id"])
            if info.get("selection") and ctx.workload_id == workload_id:
                prior.setdefault(info["selection"], []).append(ctx.protocol["job_id"])
        decision["measured_rewrites"] = prior
    options = explore(arm, decision, inv["methods"], sources, compositions=compositions)
    for option in options:
        if web_docs:
            evidence = web_evidence(option['ops'], web_docs)
            option['web_evidence'] = evidence
            option['risks'].extend(dict.fromkeys(row['risk'] for row in evidence))
    # Pick the strongest applicable source comparison. The generated rewrite is self-derived.
    origin = max(extracted, key=lambda m: sum(len(p["comparisons"][m]["shared"]) for p in options))
    for option in options:
        option["admission"] = review_option(option, extracted[origin], inv, row)
    answer = _analyze(store, manifest, row, arm, options, hlo_ref, spec["problem"], keys[origin], decision)
    draft = api.seal_research(store, initial.id, answer, key=key + "-draft")
    choices = {c["id"]: c for c in options}
    reviews = {p["id"]: _review(store, p, choices[p["id"]]) for p in answer["plan_set"]["plans"]}
    revised = api.revise_research(store, initial.id, draft.id, list(reviews.values()), key=key + "-revision")
    final = _analyze(
        store,
        api.research_manifest(store, revised.id),
        row,
        arm,
        options,
        hlo_ref,
        spec["problem"],
        keys[origin],
        decision,
        reviews,
    )
    sealed = api.seal_research(store, revised.id, final, key=key + "-reviewed")
    pinned = api.read_research_draft(store, sealed.id)["result"]
    plans = pinned["plan_set"]["plans"]
    selected, cpu = full_check(select(plans, options), options, arm, fixture_path.parent)
    record = store.artifacts.put(
        canonical_json({"decision": decision, "options": options, "inventory": inv, "cpu": cpu, "web_archives": web_archives}).encode()
    )
    note = Decision(
        "study-" + key,
        b["task_id"],
        "note",
        row["strategy"],
        "Offline structural research and full input checks",
        {
            "type": "method1.research.v1",
            "strategy_id": row["strategy"],
            "context_id": b["context_id"],
            "parent_id": b["parent_id"],
            "draft_id": sealed.id,
            "record_ref": asdict(record),
            "selected": selected,
            "executable": False,
        },
    )
    store.append(note, note.id)
    return {
        "schema_version": 1,
        "kernel": kernel,
        "decision": decision,
        "options": options,
        "selected": selected,
        "cpu": cpu,
        "note": note.id,
        "reviewed_draft": sealed.id,
        "executable": False,
        "search": retrieval,
        "web_archives": web_archives,
        "inventory_digest": inv["digest"],
        "coverage": inv["coverage"],
        "extracted": list(extracted),
        "analyzer": pinned,
    }
