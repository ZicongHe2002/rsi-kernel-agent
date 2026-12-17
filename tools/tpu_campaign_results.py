"""Post-admission checks and writeback for the paired confirmation batch."""

from dataclasses import asdict
from itertools import pairwise
from math import isclose

from tpu_campaign_history import (
    KERNELS,
    C,
    D,
    check,
    database,
    read,
    write,
)
from tpu_method1 import sha

from rsi_kernel_agent.contracts import Decision, canonical_json
from rsi_kernel_agent.workflow.tpu_feedback import publish_feedback
from rsi_kernel_agent.workflow.tpu_history import paired_summary
from rsi_kernel_agent.workflow.tpu_replay import import_report


def summarize():
    store = database()
    evidence = D / "evidence"
    source_report = import_report(evidence / "report.json")
    report = read(source_report)
    check(
        report["job_status"] == "SUCCEEDED"
        and report["round_status"] == "completed"
        and report["job_id"] == read(D / "state/submission.json")["job_id"]
        and report["round_sha256"] == sha(D / "round.json"),
        "wrong job",
    )
    rows = report["rows"]
    check(
        [r["candidate_id"] for r in rows] == read(D / "experiment.json")["order"] and len(rows) == 33,
        "unexpected execution order",
    )
    check(len({r["environment_key"] for r in rows}) == 1, "different runtime environments")
    check(all(a["end"] <= b["start"] for a, b in pairwise(rows)), "overlapping trials")
    check(
        all(
            r["eligible"]
            and not r["issues"]
            and r["profile"]["qualified"]
            and r["graph"]["passed"]
            and r["numerics"]["passed"]
            for r in rows
        ),
        "not all trials valid",
    )
    windows = [w for r in rows for w in r["profile"]["windows"]]
    check(
        len({w["raw_xplane"]["sha256"] for w in windows}) == len(windows) == 99
        and all(w["qualified"] and w["raw_qualified"] and len(w["samples_ps"]) == 20 for w in windows),
        "incomplete XPlane",
    )
    abi = read(evidence / "decode-abi.json")
    check(
        len(abi) == 11
        and all(
            a["cache_matches"]
            and a["cache"]["size_bytes"] == 167772160
            and len(a["hlo"]) == 2
            and all(h["matches"] for h in a["hlo"].values())
            for a in abi
        ),
        "cache or graph mismatch",
    )
    check(
        all(r["numerics"]["leaves"][1]["byte_identical"] for r in rows if r["kernel"] == "mla_decode"),
        "cache bytes differ",
    )
    l2 = [
        v
        for r in rows
        if r["kernel"] == "mla_fwd"
        for v in r["numerics"]["relative_l2_global_then_512_windows"]
    ]
    check(len(l2) == 33 and max(l2) <= 0.02, "forward precision")
    groups = {}
    memory = read(D / "history/memory-5.json")
    check(
        len(memory["rows"]) == 158
        and sum(v["ms"] is not None for v in memory["rows"]) == 153
        and len({r["binding"]["candidate_id"] for r in memory["rows"]}) == 87,
        "incorrect historical counts",
    )
    index = read(D / "history/methods.json")
    for k in KERNELS:
        pairs = [b for b in report["brackets"] if b["kernel"] == k]
        comparison = paired_summary(pairs)
        controls = [r["profile"]["pooled_us"]["p50"] for r in rows if r["kernel"] == k and r["baseline"]]
        comparison["baseline_us"] = controls
        component = read(D / "integration.json")["components"][k]
        note = store.get(component["controller"])
        method_id = component["admission"]["method_id"]
        method_pin = index["pins"][method_id]
        sequence = [r for r in rows if r["kernel"] == k]
        for offset, pair in enumerate(pairs):
            triple = sequence[2 * offset : 2 * offset + 3]
            check(
                [r["run_id"] for r in triple] == [pair[x] for x in ("before", "run_id", "after")]
                and [r["profile"]["pooled_us"]["p50"] for r in triple] == pair["p50_us"]
                and [r["baseline"] for r in triple] == [True, False, True]
                and triple[1]["candidate_id"] == pair["candidate"],
                "detached bracket",
            )
        check(
            [b["candidate"] for b in pairs] == [v["id"] for v in note.details["rows"]],
            "controller order drift",
        )
        calls = [x for x in memory["rows"] if x["kernel"] == k and x["job"] == str(report["job_id"])]
        check(
            len(calls) == 11
            and all(store.get(x["evaluation_id"]).latency_ms == x["ms"] and x["ms"] for x in calls),
            "Memory evaluations differ",
        )
        check(
            all(
                r["fixture_sha256"] == read(C / "round-04/yaml-locks.json")[k]["fixture_sha256"]
                for r in rows
                if r["kernel"] == k
            ),
            "fixture drift",
        )
        by_run = {c["original_run"]: c for c in calls}
        for row in sequence:
            call = by_run[row["run_id"]]
            check(
                call["original_id"] == row["candidate_id"]
                and isclose(1000 * call["ms"], row["profile"]["pooled_us"]["p50"], abs_tol=1e-9),
                "misbound latency",
            )
        links = {
            v.details["run_id"]: v.details
            for v in store.history(note.task_id)
            if isinstance(v, Decision)
            and v.details.get("type") == "knowledge_link.v1"
            and v.details["method_id"] == method_id
            and v.details["method_note_revision"] == method_pin["revision"]
        }
        for call in calls:
            link = links.get(call["binding"]["run_id"])
            check(
                link
                and link["candidate_id"] == call["binding"]["candidate_id"]
                and link["evidence_ids"] == list(store.get(call["evaluation_id"]).evidence_ids),
                "missing method evidence",
            )
        ref = asdict(store.artifacts.put(canonical_json(comparison).encode()))
        decision, snapshot = publish_feedback(
            store,
            note,
            component["admission"]["strategy_id"],
            calls[0]["binding"]["context_id"],
            {
                "review_ref": note.details["review_ref"],
                "method_id": method_id,
                "method_revision": method_pin["revision"],
                "comparison_ref": ref,
                "evaluations": [x["evaluation_id"] for x in calls],
                "report_sha256": sha(source_report),
            },
        )
        groups[k] = dict(**comparison, feedback=decision.id, snapshot=snapshot)
        print(
            k, comparison["p50_us"], comparison["b_vs_a_reduction_pct"], comparison["c_vs_b_reduction_pct"]
        )
    write(
        evidence / "comparison.json",
        {
            "job_id": report["job_id"],
            "raw_windows": len(windows),
            "samples": len(windows) * 20,
            "max_forward_l2": max(l2),
            "cache_count": len(abi),
            "groups": groups,
            "source_report": sha(source_report),
        },
    )


if __name__ == "__main__":
    summarize()
