"""Import checked, archived Method1 runs. A replay cannot confirm a winner."""

import json
import math
from dataclasses import asdict
from hashlib import sha256
from statistics import median

from ..associations import MemoryWriter
from ..contracts import (
    Candidate,
    CandidateIdentity,
    EvaluationBundle,
    EvaluationContext,
    Evidence,
    ParentCandidate,
    Plan,
    Run,
    RunEvent,
    Strategy,
    Task,
    Workload,
    canonical_json,
)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def restore_sections(table, ids):
    """Reconstruct only the documented rows. Keep the source revision distinct."""
    rows = {}
    for line in table.splitlines():
        if line.startswith("| hist-"):
            key = line.split(" / ", 1)[0][2:]
            check(key not in rows, "duplicate history row")
            rows[key] = line
    check(set(rows) == set(ids) and len(rows) == len(ids), "history manifest mismatch")
    return "\n\n".join(f"## {key}\n\n{rows[key]}" for key in ids) + "\n"


def validate_row(row, candidate):
    check(
        row["candidate_id"] == candidate["id"]
        and all(row[k] == candidate[k] for k in ("kernel", "baseline", "parent_candidate_id")),
        "run does not belong to this candidate",
    )
    check(
        row["execution"] == "succeeded"
        and row["numerics"]["passed"] is True
        and row["graph"]["passed"] is True,
        "only checked successful executions can enter this importer",
    )
    profile = row["profile"]
    if not (row["eligible"] is True and profile["qualified"] is True):
        return None
    windows = profile["windows"]
    check(
        len(windows) == 3 and all(len(w["samples_ps"]) == 20 and w["qualified"] is True for w in windows),
        "incomplete timing",
    )
    samples = [s for w in windows for s in w["samples_ps"]]
    check(all(math.isfinite(s) and s > 0 for s in samples), "bad sample")
    us = median(samples) / 1_000_000
    check(math.isclose(us, profile["pooled_us"]["p50"], abs_tol=1e-9), "p50 mismatch")
    return us / 1000


def import_job(store, spec_file, report_file, payload, methods, pins):
    """Retain original run/candidate names under a job namespace and pin exact raw artifacts."""
    raw, report_raw = spec_file.read_bytes(), report_file.read_bytes()
    spec, report = json.loads(raw), json.loads(report_raw)
    check(
        sha256(raw).hexdigest() == report["round_sha256"] and spec["round_id"] == report["round_id"],
        "bad round digest or identity",
    )
    job = str(report["job_id"])
    prefix = "job-" + job + "-"
    rows = report["rows"]
    candidates = {c["id"]: c for c in spec["candidates"]}
    check(
        len(candidates) == len(spec["candidates"])
        and set(candidates) == {r["candidate_id"] for r in rows}
        and len({r["run_id"] for r in rows}) == len(rows),
        "duplicate or incomplete batch",
    )
    seen, fixtures, sources = set(), {}, {}
    for r in rows:
        k = r["kernel"]
        check(fixtures.setdefault(k, r["fixture_sha256"]) == r["fixture_sha256"], "mixed fixtures")
        if validate_row(r, candidates[r["candidate_id"]]) is not None:
            for w in r["profile"]["windows"]:
                path = w["raw_xplane"]["path"]
                check(
                    path.startswith("runs/" + r["run_id"] + "/") and path not in seen,
                    "foreign or reused XPlane",
                )
                seen.add(path)
    for cid, c in candidates.items():
        path = "pallas_kernels/kernels/" + c["kernel"] + ".py"
        src = (payload / c["source_root"] / path).resolve()
        check(src.is_relative_to(payload.resolve()), "invalid source path")
        sources[cid] = src.read_bytes()
        check(
            sha256(sources[cid]).hexdigest() == c["source_files"][path]
            and sha256(canonical_json(c["config"]).encode()).hexdigest() == c["config_sha256"],
            "source or config has changed: " + cid,
        )
    writer = MemoryWriter(store)

    def add(record):
        store.append(record, record.id)
        return record.id

    def put(value):
        return store.artifacts.put(canonical_json(value).encode())

    report_ref, spec_ref = store.artifacts.put(report_raw), store.artifacts.put(raw)
    results = []
    for cid, c in sorted(candidates.items(), key=lambda item: not item[1]["baseline"]):
        k = c["kernel"]
        calls = [x for x in rows if x["candidate_id"] == cid]
        task = add(Task("tpu-" + k, k, "method1-v1"))
        workload = add(
            Workload(
                task + "-" + fixtures[k],
                task,
                {
                    "cases": [{"id": "frozen", "shape": c["config"]["shape"]}],
                    "fixture_sha256": fixtures[k],
                    "dtype": c["config"]["dtype"],
                    "seed": c["config"]["seed"],
                },
            )
        )
        context = add(
            EvaluationContext(
                prefix + k,
                task,
                workload,
                calls[0]["environment"],
                {
                    "benchmark": {"scope": "full_call", "unit": "ms"},
                    "job_id": job,
                    "round_id": spec["round_id"],
                    "payload_sha256": report["payload_sha256"],
                },
                "saved",
            )
        )
        strategy = add(Strategy(task + "-route", task, k + " Pallas tuning"))
        refs = [
            store.artifacts.put(sources[cid]),
            put(c["config"]),
            put(
                {
                    "source_commit": c["source_commit"],
                    "source_files": c["source_files"],
                    "jax": c["expected_jax"],
                }
            ),
        ]
        identity = CandidateIdentity(*(ref.digest for ref in refs))
        name = prefix + cid
        parent = (
            add(ParentCandidate("anchor-" + name, task, identity))
            if c["baseline"]
            else "parent-" + prefix + c["parent_candidate_id"]
        )
        plan = add(Plan("plan-" + name, strategy, c["method_label"]))
        writer.bind_plan(plan, parent, "bind-" + name)
        candidate = add(Candidate("candidate-" + name, plan, parent, identity))
        retained = add(ParentCandidate("parent-" + name, task, identity, candidate))
        for r in calls:
            check(r["environment"] == calls[0]["environment"], "mixed runtime environment")
            ms = validate_row(r, c)
            rid = prefix + r["run_id"]
            run = add(Run("run-" + rid, candidate, context))
            previous = None
            for state, phase in (("running", "active"), ("succeeded", "finished")):
                event = RunEvent(
                    state + "-" + rid, run, state, phase, "Archived Method1 execution, Job " + job
                )
                store.transition(event, previous, event.id)
                previous = event.id
            provenance = {
                "provenance": "saved",
                "job_id": job,
                "run_id": r["run_id"],
                "candidate_id": cid,
                "report_sha256": report_ref.digest,
                "download_manifest_sha256": report["download_manifest_sha256"],
            }
            if ms is None:
                provenance["reason"] = "Timing not eligible under archived qualification rules"
            eid = add(
                Evidence(
                    "timing-" + rid,
                    run,
                    "measured_timing",
                    "available" if ms else "unavailable",
                    "completed",
                    "supported" if ms else "inconclusive",
                    ms,
                    "ms" if ms else None,
                    (put(r), report_ref, spec_ref),
                    source=provenance,
                )
            )
            evaluation = add(
                EvaluationBundle(
                    "eval-" + rid, run, "passed", "valid" if ms else "invalid", ms, False, (eid,)
                )
            )
            for method in methods.get(k, ()):
                pin = pins[method.method_id]
                writer.link_method(
                    method,
                    pin["note_id"],
                    pin["revision"],
                    plan,
                    parent,
                    "Retrospective kernel reference, no causal or efficacy claim",
                    "link-" + rid + method.method_id,
                    candidate_id=candidate,
                    run_id=run,
                    evidence_ids=(eid,),
                )
            binding = {
                "task_id": task,
                "workload_id": workload,
                "context_id": context,
                "parent_id": retained,
                "candidate_id": candidate,
                "candidate_identity": asdict(identity),
                "source_ref": asdict(refs[0]),
                "config_ref": asdict(refs[1]),
                "build_ref": asdict(refs[2]),
                "source_bundle_ref": None,
                "case_id": "frozen",
                "specialization_ref": None,
                "input_manifest_ref": None,
                "run_id": run,
                "provenance": "saved",
            }
            results.append(
                {
                    "job": job,
                    "kernel": k,
                    "strategy": strategy,
                    "original_id": cid,
                    "original_run": r["run_id"],
                    "binding": binding,
                    "baseline": c["baseline"],
                    "anchor": parent,
                    "evaluation_id": evaluation,
                    "ms": ms,
                }
            )
    return results


def paired_summary(rows):
    """A B C B A is descriptive. Do not promote a winner on two retests."""
    from statistics import mean

    check(len(rows) == 5, "incomplete bracket set")
    a, b, c = [x["candidate"] for x in rows[:3]]
    check(
        len({a, b, c}) == 3 and [x["candidate"] for x in rows[3:]] == [b + "-repeat", a + "-repeat"],
        "invalid pairing",
    )
    check(
        all(
            r["status"] == "descriptive_only"
            and r["is_direct_parent"]
            and len(r["p50_us"]) == 3
            and all(math.isfinite(t) and t > 0 for t in r["p50_us"])
            for r in rows
        ),
        "unqualified bracket",
    )
    times = [r["p50_us"][1] for r in rows]
    values = {"A": [times[0], times[4]], "B": [times[1], times[3]], "C": [times[2]]}
    means = {k: mean(v) for k, v in values.items()}
    direction = (
        "B" if max(values["B"]) < min(values["A"]) else "A" if max(values["A"]) < min(values["B"]) else None
    )
    return {
        "identities": {"A": a, "B": b, "C": c},
        "p50_us": values,
        "means_us": means,
        "repeated_direction": direction,
        "b_vs_a_reduction_pct": 100 * (1 - means["B"] / means["A"]),
        "c_vs_b_reduction_pct": 100 * (1 - means["C"] / means["B"]),
        "adjacent_reduction_pct": [
            100 * (1 - t / mean([left, right])) for left, t, right in [r["p50_us"] for r in rows]
        ],
        "winner_confirmed": False,
    }
