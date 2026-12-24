"""Replay a frozen research screen without granting promotion or writing shared memory."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from .flex import select_probes
from .memory import MemoryProjection
from .policy import PolicyRegistry


def diagnose(effects, *, cutoff):
    memory = MemoryProjection()
    facts = []
    for row in effects:
        created = row.get("created")
        if (row.get("group", "research") != "research" or type(created) is not int or created >= cutoff
                or row.get("status") != "observed" or row.get("confirmation") is not False
                or row.get("provenance") != f"live:method1:{created}:screen_only"
                or row.get("previous_context", {}).get("job") != created
                or row.get("evidence_id") != row.get("effect_id")
                or memory.import_record(row)["status"] != "imported"):
            raise ValueError("invalid research screen effect")
        errors = row["counterexamples"]
        if (not isinstance(errors, list) or len(set(errors)) != len(errors)
                or row["prediction_status"] != ("contradicted" if errors else "observed")):
            raise ValueError("inconsistent prediction status")
        if errors:
            facts.append(dict(id="prediction/" + row["effect_id"], kind="prediction_error",
                              hypotheses=errors, workload=row["workload"], refs=[row["effect_id"], row["raw_stats_digest"]],
                              alternative="The observed decision depends on the threshold and compiled program identity."))
    return facts


def choose_probes(policy, matrix, budget):
    """Decision replay requires predictions only. No observations are passed in."""
    if not matrix or not 1 <= budget <= len(matrix) or len(set(map(len, matrix.values()))) != 1:
        raise ValueError("invalid probe pool")
    mode = policy.get("experiment_design", {}).get("mode", "legacy")
    if mode == "discriminating_probe":
        selected = select_probes(matrix, budget=budget)["selected"]
    elif mode == "legacy":
        selected = list(matrix)[:budget]
    else:
        raise ValueError("unsupported probe policy")
    pairs = list(combinations(range(len(next(iter(matrix.values())))), 2))
    covered = sum(any(matrix[key][i] != matrix[key][j] for key in selected) for i, j in pairs)
    return dict(mode=mode, selected=selected, covered_pairs=covered, total_pairs=len(pairs))


def screen_epoch(projection, manifest, effects, *, cutoff):
    job = projection["job"]
    if (type(job) is not int or projection.get("schema_version") != "rsi.screen-projection.v1"
            or projection.get("scope") != "screen_only" or projection.get("confirmation") is not False
            or manifest.get("predictions_frozen") is not True or not effects or effects != projection["effects"]
            or effects != [e for layout in projection["layouts"] for e in layout["effects"]]
            or any(e["created"] != job for e in effects)):
        raise ValueError("screen projection binding")
    matrix = {p["layout"]: p["bits"] for p in manifest["predictions"] if p.get("hypotheses") == list("RFNU")}
    if list(matrix) != manifest["selected_layouts"]:
        raise ValueError("frozen layout order")
    facts = diagnose(effects, cutoff=cutoff)
    errors = Counter(h for f in facts for h in f["hypotheses"])
    if dict(errors) != {k:len(v) for k, v in projection["prediction_errors"].items()}:
        raise ValueError("counterexample binding")
    registry = PolicyRegistry(initial_id="R0", initial_policy={"experiment_design": {"mode": "legacy"}})
    result = registry.epoch(facts, expected_metric="covered_pairs")
    replay = {}
    if result["status"] == "trial" and matrix:
        trial = registry.snapshot()["versions"][result["version_id"]]
        budget = min(3, len(matrix))
        replay = dict(budget=budget, parent=choose_probes(registry.current()["policy"], matrix, budget),
                      trial=choose_probes(trial["policy"], matrix, budget),
                      protocol="fixed_order_vs_separating_subset_on_training_predictions")
    return registry, dict(schema_version="rsi.research-diagnosis.v1", job=job, archive=projection["archive"],
                          evidence_kind="live", scope="screen_only", cutoff_exclusive=cutoff,
                          effects=len(effects), facts=facts, prediction_errors=dict(errors), result=result,
                          behavior_replay=replay, parent_scope="local_diagnostic_baseline", decision="retain",
                          promotion="blocked_without_independent_evaluator", shared_memory_written=False)


def run_diagnosis(projection_dir, round_path, effects_path, out, cutoff):
    src = Path(projection_dir)
    blob = (src / "screen-projection.v1.json").read_bytes()
    digest = sha256(blob).hexdigest()
    if digest != (src / "screen-projection.sha256").read_text().strip():
        raise ValueError("screen digest mismatch")
    plan = Path(round_path).read_bytes()
    reg, record = screen_epoch(json.loads(blob), json.loads(plan)["manifest"],
                               json.loads(Path(effects_path).read_bytes()), cutoff=cutoff)
    record.update(projection_digest=digest, round_digest=sha256(plan).hexdigest())
    registry_path = Path(out) / "registry-r0.json"
    epoch_path = Path(out) / ("epoch-" + str(record["job"]) + ".json")
    if epoch_path.exists() and json.loads(epoch_path.read_bytes()) != record:
        raise ValueError("epoch conflict")
    if registry_path.exists():
        if PolicyRegistry.load(registry_path).snapshot() != reg.snapshot():
            raise ValueError("registry conflict")
    else:
        reg.save(registry_path)
    if not epoch_path.exists():
        tmp = epoch_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + chr(10))
        tmp.replace(epoch_path)
    return record
