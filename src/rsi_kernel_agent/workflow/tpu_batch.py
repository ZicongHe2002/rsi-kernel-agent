"""Admit bounded source variants for measurement, without promotion or knowledge publication."""

import json
from hashlib import sha256

from ..contracts import ArtifactRef, Decision, canonical_json
from ..discovery import validate_method_review
from ..knowledge import method_from_dict
from .research import read_research_draft
from .tpu_history import check


def admit(controller, report, parent, rounds, sources, rationale):
    store = controller.store
    note = store.get(report["note"])
    stored = json.loads(store.artifacts.read(ArtifactRef(**note.details["record_ref"])))
    check(
        note.task_id == controller.task_id == "tpu-" + report["kernel"]
        and all(report[k] == stored[k] for k in ("cpu", "options", "decision")),
        "Foreign or edited research",
    )
    result = read_research_draft(store, note.details["draft_id"])["result"]
    selected = note.details["selected"]
    check(
        selected
        and report["selected"] == selected
        and report["analyzer"] == result
        and any(
            p["id"] == selected and p["status"] == "research_design_reviewed"
            for p in result["plan_set"]["plans"]
        ),
        "Missing reviewed selection",
    )
    opt = next(o for o in report["options"] if o["id"] == selected)
    trials = opt["checks"]
    decision = report["decision"]
    arm = next(a for a in decision["arms"] if a["first"] == decision["parent_run"])
    binding = parent["binding"]
    check(
        parent["original_run"] == decision["parent_run"]
        and binding["parent_id"] == note.details["parent_id"]
        and binding["context_id"] == decision["context_id"] == note.details["context_id"]
        and arm["n"] >= 2
        and arm["source"] == binding["source_ref"]["digest"],
        "Incorrect comparator",
    )
    check(
        report["extracted"]
        and report["search"]["availability"]["knowledge"] == "available"
        and trials["negative_controls"] == len(trials["cases"]) > 0
        and not trials["failures"]
        and not trials["rounded_failures"]
        and opt["derivation"]["valid"]
        and opt["review"]["cost"]
        and report["cpu"]["status"] == "passed"
        and report["cpu"]["ops"] == opt["ops"],
        "Incomplete gates",
    )
    inv = stored["inventory"]
    proposal = opt["admission"]
    method = method_from_dict(proposal["method"])
    review = validate_method_review(method, proposal["request"], inv)
    check(
        review == proposal["review"] and review["coverage"]["complete"] and rationale.strip(),
        "Review drift",
    )
    # A measured trial on the existing Pallas route can be allowed without claiming global novelty.
    request = dict(
        proposal["request"],
        route_action="retry",
        strategy_id=parent["strategy"],
        mechanism_difference=review["mechanism_difference"] + " " + rationale,
    )
    reviewed = validate_method_review(method, request, inv)
    check(reviewed["coverage"]["complete"] and reviewed["route_action"] == "retry", "Incomplete review")
    hashes = {key: sha256(value).hexdigest() for key, value in sources.items()}
    check(
        set(hashes) == set("ABC") and hashes["A"] == arm["source"] and len(set(hashes.values())) == 3,
        "Invalid treatment or control",
    )
    seen = {v["source_ref"]["digest"] for v in inv["candidates"].values() if "source_ref" in v}
    seen.update(
        sha256(v["content"].encode()).hexdigest()
        for v in inv["references"].values()
        if v["kind"] == "Source" and v["read"]
    )
    check(not seen.intersection([hashes["B"], hashes["C"]]), "Already measured implementation")
    prefix = f"r{rounds:02d}-{report['kernel'].replace('_', '-')}-{selected.removeprefix('rewrite-')}"
    rows = []
    for i, letter in enumerate("ABCBA"):
        suffix = "-repeat" if i > 2 else ""
        cid = parent["original_id"] if letter == "A" else prefix + "-" + letter.lower()
        rows.append(
            {
                "id": cid + suffix,
                "arm": letter,
                "parent": parent["original_id"],
                "source_sha256": hashes[letter],
            }
        )
    details = {
        "type": "method1.structural_batch.v1",
        "strategy_id": parent["strategy"],
        "context_id": binding["context_id"],
        "round": rounds,
        "parent_job": decision["job_id"],
        "parent_run": binding["run_id"],
        "parent_candidate": binding["candidate_id"],
        "study": note.id,
        "selection": selected,
        "rationale": rationale,
        "rows": rows,
        "review": reviewed,
        "eligibility": "cpu_preflight_only",
        "promoted": False,
        "source_refs": {},
    }
    for k, raw in sources.items():
        details["source_refs"][k] = store.artifacts.put(raw).digest
    key = "structural-batch-" + sha256(canonical_json(details).encode()).hexdigest()[:24]
    entry = Decision(
        key, controller.task_id, "note", parent["strategy"], "Prepare isolated measured comparison", details
    )
    store.append(entry, entry.id)
    return entry
