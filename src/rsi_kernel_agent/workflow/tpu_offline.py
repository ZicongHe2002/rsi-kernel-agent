"""Journaled preparation of paired offline Method1 trials from a reviewed design."""

import json
from hashlib import sha256

from ..contracts import ArtifactRef, Decision, canonical_json
from ..discovery import validate_method_review
from ..knowledge import method_from_dict
from .research import effective_reviews, read_research_draft, read_research_input
from .tpu_history import check


def generate_variants(plan, verdict, inputs):
    check(
        plan.get("status") == "research_design_reviewed"
        and plan["research"]["validation"]
        == {
            "derivation": "reviewed_under_assumptions",
            "numerics": "passed",
            "finite_precision": "checked_in_declared_domain",
            "cost": "modeled",
        },
        "incomplete research",
    )
    check(
        verdict.get("route_action") == "reuse"
        and not verdict["limitations"]
        and verdict["new_method"] is False
        and verdict["strategy_id"] == plan["strategy_id"],
        "route not admitted",
    )
    check(len(inputs) == 3 and [v["id"] for v in inputs] == plan["variants"], "unreviewed variants")
    fixed = [{k: v for k, v in r["config"].items() if k != "tiling"} for r in inputs]
    check(fixed[0] == fixed[1] == fixed[2], "input drift")
    rows = [
        {"parent": v.get("origin", v["id"]), "id": v["id"], "tiling": v["config"]["tiling"]} for v in inputs
    ]
    rows += [dict(r, id=r["id"] + "-repeat") for r in reversed(rows[:2])]
    check(len({r["id"] for r in rows}) == 5, "duplicate variant")
    return rows


def prepare(controller, key, draft_id, review_ref, inputs):
    """Never execute research text. Pin exact review, source parents and emitted tiling requests."""
    store = controller.store
    raw = store.artifacts.read(ArtifactRef(**review_ref))
    evidence = json.loads(raw)
    review = evidence["classification"]
    checked = validate_method_review(
        method_from_dict(review["method"]), evidence["request"], evidence["inventory"]
    )
    check(
        checked == review["review"]
        and checked["task_id"] == controller.task_id
        and checked["coverage"]["complete"]
        and checked["route_action"] == "reuse"
        and checked["global_relation"] == "same"
        and checked["closest_method_id"] == review["method"]["method_id"],
        "review differs or incomplete",
    )
    draft = read_research_draft(store, draft_id)
    (plan,) = draft["result"]["plan_set"]["plans"]
    check(
        store.get(draft_id).task_id == controller.task_id
        and checked["strategy_id"] == plan["strategy_id"]
        and store.get(plan["parent_id"]).candidate_id == inputs[0]["candidate_id"],
        "different reviewed parent",
    )
    for item in inputs:
        parent = store.get(item["candidate_id"])
        check(
            "source:" + parent.id in checked["code_refs"]
            and store.get(parent.plan_id).strategy_id == plan["strategy_id"],
            "unreviewed parent source",
        )
        cfg = json.loads(store.artifacts.read(ArtifactRef(**item["original_config_ref"])))
        check(
            parent.identity.config_digest == item["original_config_ref"]["digest"]
            and dict(cfg, tiling=item["config"]["tiling"]) == item["config"],
            "unreviewed config change",
        )
    rows = generate_variants(plan, review["classification"], inputs)
    frozen, _ = read_research_input(store, draft["input_id"])
    (matching,) = [
        v
        for v in effective_reviews(store, frozen)
        if v["hypothesis_digest"] == plan["research"]["hypothesis_digest"]
    ]
    cost = json.loads(store.artifacts.read(ArtifactRef(**matching["cost"]["report_ref"])))
    check_geometry(inputs[0], cost["original"])
    check_geometry(inputs[2], cost["transformed"])
    check(
        inputs[1]["config"]
        == json.loads(store.artifacts.read(ArtifactRef(**inputs[1]["original_config_ref"]))),
        "repeat must use previous challenger config",
    )
    check(inputs[2]["candidate_id"] == inputs[1]["candidate_id"], "exploration requires challenger source")
    receipt = {
        "type": "method1.offline_batch.v1",
        "draft_id": draft_id,
        "review_ref": review_ref,
        "inputs": inputs,
        "rows": rows,
        "executable": False,
        "next_gate": "cpu",
    }
    rid = "method1-offline-" + sha256(canonical_json([controller.task_id, key]).encode()).hexdigest()
    with controller.journal.lock():
        state = controller.journal.load()
        check(not state["cancelled"] and plan["strategy_id"] not in state["paused"], "inactive workflow")
        batches = state.setdefault("offline_batches", {})
        intent = sha256(canonical_json(receipt).encode()).hexdigest()
        check(rid not in batches or batches[rid]["digest"] == intent, "changed batch on resume")
        if rid not in batches:
            batches[rid] = {"digest": intent, "status": "preparing"}
            controller._save(state, "Prepare reviewed Method1 trials")
            state = controller.journal.load()
            batches = state["offline_batches"]
        note = Decision(
            rid, controller.task_id, "note", plan["parent_id"], "CPU validation required", receipt
        )
        store.append(note, rid)
        if batches[rid]["status"] != "prepared":
            batches[rid]["status"] = "prepared"
            controller._save(state, "Prepared paired Method1 trials for CPU checks")
    return store.get(rid)


def check_binding(details, candidates, digests):
    """Prove CPU/TPU variants carry the exact reviewed parent file, config and order."""
    rows = details["rows"]
    check([v["id"] for v in candidates] == [r["id"] for r in rows], "wrong trial order or coverage")
    by_id = {v["id"]: v for v in details["inputs"]}
    for row, trial in zip(rows, candidates, strict=True):
        proposed = by_id[row["id"].removesuffix("-repeat")]
        check(
            not trial["baseline"]
            and trial["config"] == proposed["config"]
            and row["tiling"] == trial["config"]["tiling"]
            and row["parent"] == proposed["origin"],
            "trial drift",
        )
        source = "pallas_kernels/kernels/" + trial["kernel"] + ".py"
        check(trial["source_files"][source] == digests[proposed["candidate_id"]], "parent code drift")


def check_geometry(trial, model):
    cfg = trial["config"]
    k, t, s = cfg["kernel"], cfg["tiling"], cfg["shape"]
    if k == "gqa_fwd":
        dims = (
            s["seq_len"],
            s["seq_len"],
            s["head_dim"],
            t["q_compute_tile"],
            t["kv_compute_tile"] * t["kv_compute_merge_tile"],
            s["head_dim"],
        )
    elif k == "mla_decode":
        depth = s["lkv_dim"] + s["r_dim"]
        dims = (s["num_q_heads"], s["seq_len"], depth, s["num_q_heads"], t["block_size"], depth)
    else:
        check(k == "mla_fwd", "unknown tile proxy")
        dims = (
            s["seq_len"],
            s["qk_nope_head_dim"],
            s["q_latent_dim"],
            t["block_q"],
            s["qk_nope_head_dim"],
            t["block_rq"],
        )
    expected = dict(zip(("m", "n", "k", "tile_m", "tile_n", "tile_k"), dims), dtype_bytes=2)
    check(model["model"] == "tile" and model["inputs"] == expected, "geometry differs from reviewed cost")
