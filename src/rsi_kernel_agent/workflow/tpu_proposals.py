"""Bounded, non-executable tiling proposals from one paired Method1 context."""

import json
import math
from statistics import mean

from ..contracts import ArtifactRef, EvaluationBundle
from .tpu_history import check


def propose_tiles(trials):
    """Retest the paired control and fastest distinct challenger, then vary one tile."""
    by_id = {r["id"]: r for r in trials}
    check(len(trials) >= 3 and len(by_id) == len(trials), "duplicate or insufficient history")
    for r in trials:
        t = r["ms"]
        check(type(t) in (int, float) and math.isfinite(t) and t > 0, "unqualified latency")
    fixed = [{k: v for k, v in r["config"].items() if k != "tiling"} for r in trials]
    check(all(f == fixed[0] for f in fixed), "workload drift")
    repeats = [x for x in by_id if x.endswith("-repeat")]
    check(len(repeats) == 1, "expected one repeated control")
    repeat = by_id[repeats[0]]
    control = by_id.get(repeat["id"].removesuffix("-repeat"))
    check(
        control and all(control[k] == repeat[k] for k in ("source", "config")), "different repeated control"
    )
    choices = [r for r in trials if (r["source"], r["config"]) != (control["source"], control["config"])]
    check(choices, "no distinct challenger")
    other = min(choices, key=lambda x: (x["ms"], x["id"]))
    cfg = other["config"]
    k, shape, tiles = cfg["kernel"], cfg["shape"], cfg["tiling"]
    if k == "gqa_fwd":
        axis = "kv_compute_merge_tile"
        extent = shape["seq_len"] // tiles["kv_compute_tile"]
        check(shape["seq_len"] % tiles["kv_compute_tile"] == 0, "GQA partial tail")
        options = [tiles[axis] // (2**i) for i in range(1, tiles[axis].bit_length())]
    elif k == "mla_decode":
        axis = "block_size"
        extent = shape["seq_len"]
        options = [
            tiles[axis] * (2**i) for i in range(1, extent.bit_length()) if tiles[axis] * (2**i) <= extent
        ]
    else:
        check(k == "mla_fwd", "unreviewed workload")
        axis = "block_rq"
        extent = shape["q_latent_dim"]
        options = range(tiles[axis] + 128, extent + 1, 128)
    tried = [r["config"]["tiling"] for r in trials if r["source"] == other["source"]]
    eligible = [v for v in options if v > 0 and extent % v == 0 and {**tiles, axis: v} not in tried]
    check(eligible, "no untried divisible tile")
    return {
        "control": control["id"],
        "control_mean_ms": mean([control["ms"], repeat["ms"]]),
        "challenger": other["id"],
        "challenger_ms": other["ms"],
        "delta": {axis: eligible[0]},
        "eligible": eligible,
        "extent": extent,
        "winner_confirmed": False,
    }


def verified_trials(controller, context_id, rows):
    """Bind each trial to stored evidence and require complete historical coverage."""
    store = controller.store
    history = {v.id: v for v in store.history(controller.task_id)}
    context = history[context_id]
    expected = {
        e.id
        for e in history.values()
        if isinstance(e, EvaluationBundle) and history[e.run_id].context_id == context_id
    }
    check(
        len(rows) == len(expected) and {r["evaluation_id"] for r in rows} == expected,
        "incomplete evaluated context",
    )
    trials = []
    for r in rows:
        evaluation = history[r["evaluation_id"]]
        run = history[evaluation.run_id]
        candidate = history[run.candidate_id]
        binding = r["binding"]
        (eid,) = evaluation.evidence_ids
        evidence = history[eid]
        check(
            run.id == binding["run_id"]
            and run.candidate_id == binding["candidate_id"]
            and run.context_id == binding["context_id"] == context_id
            and binding["workload_id"] == context.workload_id
            and candidate.identity.config_digest == binding["config_ref"]["digest"]
            and candidate.identity.source_digest == binding["source_ref"]["digest"]
            and evidence.source["job_id"] == r["job"] == context.protocol["job_id"]
            and evidence.source["candidate_id"] == r["original_id"]
            and evidence.source["run_id"] == r["original_run"]
            and evaluation.latency_ms == r["ms"]
            and evaluation.correctness == "passed"
            and evaluation.timing_validity == "valid",
            "foreign or invalid historical evaluation",
        )
        baseline = history[candidate.parent_id].candidate_id is None
        check(baseline == r["baseline"], "incorrect baseline flag")
        if not baseline:
            config = json.loads(store.artifacts.read(ArtifactRef(**binding["config_ref"])))
            trials.append(
                {
                    "id": r["original_id"],
                    "ms": evaluation.latency_ms,
                    "source": candidate.identity.source_digest,
                    "config": config,
                    "evaluation_id": evaluation.id,
                }
            )
    return trials


def from_history(controller, context_id, rows):
    context = controller.store.get(context_id)
    trials = verified_trials(controller, context_id, rows)
    result = propose_tiles(trials)
    result.update(context_id=context_id, workload_id=context.workload_id, trials=trials)
    return result
