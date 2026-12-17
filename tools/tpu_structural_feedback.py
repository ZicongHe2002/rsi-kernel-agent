"""Collect exact Method1 measurements, pin current compiler evidence and publish Memory feedback."""

import sys
from dataclasses import asdict
from itertools import pairwise

from tpu_campaign_history import (
    KERNELS,
    C,
    ExperimentStore,
    W,
    asyncio,
    check,
    import_job,
    knowledge,
    read,
    write,
)
from tpu_campaign_insights import file_hash

from rsi_kernel_agent.contracts import canonical_json
from rsi_kernel_agent.knowledge import method_from_dict
from rsi_kernel_agent.workflow.tpu_feedback import publish_feedback
from rsi_kernel_agent.workflow.tpu_history import paired_summary
from rsi_kernel_agent.workflow.tpu_llo import import_passes
from rsi_kernel_agent.workflow.tpu_replay import import_report


def verify(d):
    report_path = import_report(d / "evidence/report.json")
    obj = read(report_path)
    job = read(d / "state/submission.json")["job_id"]
    check(
        obj["job_id"] == job
        and obj["round_id"] == d.name
        and file_hash(d / "round.json") == obj["round_sha256"]
        and file_hash(d / "state/audit.zip") == obj["audit_sha256"]
        and obj["job_status"] == "SUCCEEDED"
        and obj["round_status"] == "completed",
        "Invalid publication",
    )
    rows = obj["rows"]
    check(
        [r["candidate_id"] for r in rows] == read(d / "experiment.json")["order"]
        and len(rows) == 33
        and len({r["environment_key"] for r in rows}) == 1
        and all(a["end"] <= b["start"] for a, b in pairwise(rows)),
        "Bad order or environment",
    )
    check(
        all(
            r["eligible"]
            and not r["issues"]
            and r["graph"]["passed"]
            and r["profile"]["qualified"]
            and r["numerics"]["passed"]
            for r in rows
        ),
        "Invalid records",
    )
    windows = [w for r in rows for w in r["profile"]["windows"]]
    check(
        len({w["raw_xplane"]["sha256"] for w in windows}) == len(windows) == 99
        and all(w["qualified"] and w["raw_qualified"] and len(w["samples_ps"]) == 20 for w in windows),
        "Bad XPlane",
    )
    abi = read(d / "evidence/decode-abi.json")
    check(
        len(abi) == 11
        and all(
            r["cache_matches"]
            and r["cache"]["size_bytes"] == 167772160
            and len(r["hlo"]) == 2
            and all(h["matches"] for h in r["hlo"].values())
            for r in abi
        ),
        "Cache or alias mismatch",
    )
    l2 = [
        v
        for r in rows
        if r["kernel"] == "mla_fwd"
        for v in r["numerics"]["relative_l2_global_then_512_windows"]
    ]
    check(len(l2) == 33 and max(l2) <= 0.02, "Forward precision")
    return report_path, obj


def collect(n):
    d = C / f"round-{n:02}"
    prev = C / f"round-{n - 1:02}"
    root = W / d.name / "memory"
    report_path, report = verify(d)
    job = report["job_id"]
    store = ExperimentStore(root / "store.sqlite3", root / "artifacts")
    old = read(prev / f"history/memory-{n - 1}.json")["rows"]
    entries = read(d / "controller-variants.json")
    index = read(prev / "history/methods.json")
    current = asyncio.run(knowledge().find_methods())
    refs = {}
    for k in KERNELS:
        methods = [method_from_dict(v) for v in index["groups"][k]]
        ids = read(C / entries[k]["study_file"])["extracted"]
        refs[k] = [m for m in methods if m.method_id in ids]
        check(
            {m.method_id for m in refs[k]} == set(ids)
            and ids
            and all(index["pins"][i] == current["pins"][i] for i in ids),
            "Knowledge drift",
        )
    write(d / "history/methods.json", index)
    rows = import_job(
        store, d / "round.json", report_path, W / d.name / "source/payload", refs, index["pins"]
    )
    check(len(rows) == 33 and all(r["ms"] and r["job"] == str(job) for r in rows), "Wrong evaluations")
    summaries = {}

    def publish(run, saved, summary):
        write(d / "diagnostics" / run / "attempt.json", saved)
        write(d / "diagnostics" / run / "lloscope.json", summary)
        summaries[run] = {
            u["locator"]["name"]: {k: m["value"] for k, m in u["metrics"].items() if m["value"] is not None}
            for u in summary["units"]
        }
        print("LLOscope", len(summaries), run, flush=True)

    import_passes(store, d / "state/audit.zip", rows, report, publish)
    check(len(summaries) == 33 and sum(len(u) for u in summaries.values()) == 44, "Missing LLO")
    write(d / "diagnostics/summary.json", summaries)
    groups = {}
    for k in KERNELS:
        pairs = [b for b in report["brackets"] if b["kernel"] == k]
        comparison = paired_summary(pairs)
        calls = [r for r in rows if r["kernel"] == k]
        note = store.get(entries[k]["id"])
        check(
            len(calls) == 11 and [r["candidate"] for r in pairs] == [r["id"] for r in note.details["rows"]],
            "Controller binding",
        )
        for p, design in zip(pairs, note.details["rows"], strict=True):
            matched = next(x for x in calls if x["original_run"] == p["run_id"])
            check(
                matched["binding"]["source_ref"]["digest"] == design["source_sha256"]
                and matched["original_id"] == design["id"],
                "Unplanned variant",
            )
        comparison["baseline_us"] = [r["ms"] * 1000 for r in calls if r["baseline"]]
        reference = asdict(store.artifacts.put(canonical_json(comparison).encode()))
        feedback, snapshot = publish_feedback(
            store,
            note,
            calls[0]["strategy"],
            calls[0]["binding"]["context_id"],
            {
                "method_ids": [m.method_id for m in refs[k]],
                "review": note.details["review"]["validation_status"],
                "selection": note.details["selection"],
                "comparison_ref": reference,
                "evaluations": [r["evaluation_id"] for r in calls],
                "compile_attempt_ids": [r["compile_attempt_id"] for r in calls],
                "winner_confirmed": False,
            },
        )
        groups[k] = dict(comparison, feedback=feedback.id, snapshot=snapshot)
        print(k, comparison["means_us"], flush=True)
    write(
        d / f"history/memory-{n}.json",
        {"rows": old + rows, "views": {k: v["snapshot"] for k, v in groups.items()}},
    )
    write(
        d / "evidence/comparison.json",
        {"job_id": job, "source_report": file_hash(report_path), "groups": groups},
    )
    script = (
        (C / "round-05/backup_memory.py").read_text().replace("1194", str(job)).replace("round-05", d.name)
    )
    script = script.replace("==158", f"=={len(old) + 33}").replace(
        "==87", f"=={len({r['binding']['candidate_id'] for r in old}) + 18}"
    )
    script = script.replace("def digest(path):", "DB=W/D.name/'memory'\n\ndef digest(path):")
    (d / "backup_memory.py").write_text(script)


if __name__ == "__main__":
    collect(int(sys.argv[1]))
