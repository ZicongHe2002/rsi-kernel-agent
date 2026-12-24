"""Agent-side consumer for a separately deployed, read-only evaluator export."""
import json
from math import isfinite
import os
from pathlib import Path
import re
from .experiment import digest, require


BINDINGS = {"protocol","tasks","executor","memory","policies","resources","corpus","templates","model","calibration"}


def _sha(x):
    return isinstance(x,str) and re.fullmatch("[a-f0-9]{64}",x) is not None


def validate_aggregate(plan,frozen,result):
    require(frozen["protocol_digest"]==plan["protocol_digest"] and frozen["suite"]==plan["profile"],"protocol mismatch")
    require(frozen["evaluator_id"].strip().lower() not in ("","self","agent","fixture","local"),"invalid evaluator")
    require(frozen["parent"] and frozen["trial"] and frozen["parent"]!=frozen["trial"],"arm mismatch")
    require(set(frozen["bindings"])==BINDINGS and all(_sha(d) for d in frozen["bindings"].values()),"unbound freeze")
    require(set(result)=={"schema","frozen_digest","sealed","evidence_kind","raw_stats_digest","decision","status","primary_speedup","usage"},"aggregate fields")
    require(result["schema"]=="rsi.aggregate.v1" and result["sealed"] is True and result["evidence_kind"]=="live"
            and result["frozen_digest"]==digest(frozen) and _sha(result["raw_stats_digest"]),"aggregate binding")
    require(result["decision"]=="retain" and result["status"]=="scored", "aggregate cannot activate policies")
    speed=result["primary_speedup"]
    require(type(speed) in (float,int) and isfinite(speed) and speed>0,"invalid aggregate")
    usage=result["usage"]
    require(set(usage)=={"search_events","private_events","total_events","proposals"} and
            all(type(n) is int and 0<=n<=plan["counts"][k] for k,n in usage.items()) and
            usage["total_events"]==usage["search_events"]+usage["private_events"] and
            usage["private_events"]==plan["counts"]["private_events"] and usage["proposals"]==plan["counts"]["proposals"],"usage")
    return dict(result)


def protected_json(path):
    # A chmod on an agent-owned file can be undone. Verify the complete path.
    path=Path(path)
    if os.name!="posix" or not path.is_absolute() or path.resolve(strict=True)!=path:
        raise PermissionError("external absolute path required")
    for node in (path,*path.parents):
        if node.stat().st_uid==os.geteuid() or os.access(node,os.W_OK):
            raise PermissionError("agent-writable evaluator path")
    if not path.is_file() or path.stat().st_size>65536:
        raise ValueError("invalid evaluator export")
    return json.loads(path.read_bytes())


def _policy_state_digest(row):
    return digest({k: row[k] for k in ("id", "parent", "policy", "memory", "bindings")})


def read_registry_state(path):
    path = Path(path)
    require(path.is_absolute() and path.is_file(), "registry path")
    data = json.loads(path.read_bytes())
    require(data.get("schema") == "rsi.policy-registry.v1", "registry schema")
    current = data.get("current")
    row = data.get("versions", {}).get(current)
    require(isinstance(current, str) and isinstance(row, dict) and row.get("status") == "active", "registry current")
    if current != "R0":
        require(row.get("promoted_once") is True and isinstance(row.get("promotion_receipt"), dict),
                "registry policy not accepted")
    return {"id": current, "digest": _policy_state_digest(row)}

def read_aggregate(runtime, plan, *, registry_path=None, selection_plan=None):
    config = protected_json(runtime)
    frozen = config["frozen"]
    require(frozen["bindings"]["protocol"] == plan["protocol_digest"], "wrong protocol")
    if plan["profile"] == "pilot-3arm":
        require(registry_path and selection_plan, "R1 required")
        registry, selection = load_authorized_registry(registry_path, selection_plan, config["selection_runtime"])
        active = registry.current()
        require(active["id"] == frozen["trial"] and active["parent"] == frozen["parent"] == "R0"
                and active.get("promoted_once") is True
                and active["promotion_receipt"] == selection[2]
                and frozen["selection_digest"] == digest(selection[2])
                and frozen["bindings"]["policies"] == selection[0]["bindings"]["policies"],
                "pilot policy pair does not match the accepted Selection decision")
    result = protected_json(config["aggregate"])
    require(config["aggregate_digest"] == digest(result), "unbound result")
    return validate_aggregate(plan, frozen, result)


def selection_request(plan, registry, *, parent, trial):
    """Public request for a pre-existing policy pair. No records or answers leave training."""
    require(plan["profile"] == "selection", "selection protocol required")
    versions = registry.versions
    require(parent in versions and trial in versions and versions[trial]["parent"] == parent,
            "unknown policy pair")
    pair = [versions[parent], versions[trial]]
    require(pair[0]["policy"] != pair[1]["policy"], "no policy change")
    # Exclude lifecycle state: the same binding must still verify after rollback.
    policies = [{k: row[k] for k in ("id", "parent", "policy", "memory", "bindings")} for row in pair]
    return dict(schema="rsi.selection-request.v1", parent=parent, trial=trial,
                policies_digest=digest(policies), protocol_digest=plan["protocol_digest"],
                expected_metric=pair[1]["patch"]["expected_metric"], memory="M1",
                counts=plan["counts"], primary="trial_vs_parent", min_speedup=1.02,
                max_p50_regression=.03, max_p90_regression=.05)


def check_gates(gates, speedup, request):
    checks = {"aa_passed", "behavior_changed", "retention_passed", "isolation_passed", "budget_passed"}
    counts = {"numeric_failures", "failed_submissions"}
    risk = {"worst_p50_regression": "max_p50_regression", "worst_p90_regression": "max_p90_regression"}
    require(set(gates) == checks | counts | set(risk), "gate inventory")
    require(all(type(gates[k]) is bool for k in checks), "invalid gate")
    require(all(type(gates[k]) is int and gates[k] >= 0 for k in counts), "invalid counts")
    require(all(type(gates[k]) in (int, float) and isfinite(gates[k]) and gates[k] >= -1 for k in risk),
            "invalid risk measurement")
    return (all(gates[k] for k in checks) and not any(gates[k] for k in counts)
            and all(gates[k] <= request[limit] for k, limit in risk.items())
            and speedup >= request["min_speedup"])


def _read_decision(config, plan):
    """Read two independently bound files. An aggregate by itself cannot authorize a switch."""
    frozen = config["frozen"]
    result = protected_json(config["aggregate"])
    require(digest(result) == config["aggregate_digest"], "unbound aggregate")
    validate_aggregate(plan, frozen, result)
    require(frozen["bindings"]["protocol"] == plan["protocol_digest"], "protocol binding")
    require(result["usage"]["search_events"] % plan["events_per_window"] == 0, "partial search window")
    receipt = protected_json(config["receipt"])
    require(digest(receipt) == config["receipt_digest"], "unbound decision")
    fields = {"schema_version", "receipt_id", "evaluator_id", "parent", "trial", "protocol_digest",
              "raw_stats_digest", "decision", "sealed", "issued_at", "expires_at", "gates",
              "frozen_digest", "aggregate_digest"}
    require(set(receipt) == fields and receipt["schema_version"] == "rsi.evaluator-receipt.v1"
            and receipt["decision"] in ("retain", "promote") and receipt["sealed"] is True
            and isinstance(receipt["receipt_id"], str) and receipt["receipt_id"].strip(), "decision fields")
    require(all(receipt[k] == frozen[k] for k in ("evaluator_id", "parent", "trial", "protocol_digest"))
            and receipt["raw_stats_digest"] == result["raw_stats_digest"]
            and receipt["frozen_digest"] == digest(frozen)
            and receipt["aggregate_digest"] == digest(result), "decision binding")
    require(type(receipt["issued_at"]) is int and type(receipt["expires_at"]) is int
            and 0 < receipt["issued_at"] < receipt["expires_at"], "decision lifetime")
    return frozen, result, receipt


def _validate_policy_pair(record, plan, registry):
    frozen, result, receipt = record
    request = selection_request(plan, registry, parent=frozen["parent"], trial=frozen["trial"])
    require(frozen["request_digest"] == digest(request)
            and frozen["bindings"]["policies"] == request["policies_digest"], "different policy snapshot")
    passed = check_gates(receipt["gates"], result["primary_speedup"], request)
    require(receipt["decision"] == "retain" or passed, "failed selection gates")


def load_authorized_registry(path, plan, runtime):
    """Revalidate prior accepted edges as well as the current decision when restarting."""
    from ..loop.policy import PolicyRegistry
    config = protected_json(runtime)
    current = _read_decision(config, plan)
    records = {}
    trusted = {}
    for record in [current, *(_read_decision(protected_json(p), plan) for p in config.get("history", []))]:
        receipt = record[2]
        key = receipt["receipt_id"]
        require(key not in records, "reused receipt")
        records[key] = record
        trusted[key] = dict(status="passed", evidence_kind="live", evaluator_receipt=receipt)
    registry = PolicyRegistry.load(path, receipt_lookup=trusted.get)
    for version in registry.versions.values():
        if version.get("promotion_receipt"):
            _validate_policy_pair(records[version["promotion_receipt"]["receipt_id"]], plan, registry)
    return registry, current


def apply_selection(path, registry, plan, record, *, parent, trial, now):
    frozen, _, receipt = record
    require(registry.current()["id"] == parent and frozen["parent"] == parent and frozen["trial"] == trial
            and registry.versions[trial]["status"] == "trial", "stale policy pair")
    _validate_policy_pair(record, plan, registry)
    require(receipt["issued_at"] <= now < receipt["expires_at"], "inactive decision")
    if receipt["decision"] == "retain":
        registry.versions[trial]["status"] = "rejected"
        result = dict(status="retain", reason="independent_evaluator_retain")
        registry.rejections.append(dict(version_id=trial, receipt_id=receipt["receipt_id"], verdict=result))
    else:
        evidence = dict(status="passed", evidence_kind="live", evaluator_receipt=receipt)
        result = registry.promote(trial, parent=parent, evidence=evidence)
        require(result["status"] == "promoted", "registry rejected promotion")
    registry.save(path)
    return result
