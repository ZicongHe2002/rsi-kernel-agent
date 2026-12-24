import json
import pytest
from tools import rsi_eval
from rsi_kernel_agent.loop.policy import PolicyPatch, PolicyRegistry


def trial_tree(path):
    reg = PolicyRegistry(initial_id="R0", initial_policy={"mode":"legacy"})
    patch = PolicyPatch("auto", "R0", "search", {"mode":"legacy"}, {"mode":"probe"},
                        ["e1"], "metric", "counter", ["search"], "R0", "agent")
    trial = reg.materialize_isolated(patch, memory="M1")["version_id"]
    reg.save(path)
    return reg, trial


def test_registry_round_trip_and_stale_writer(tmp_path):
    path = tmp_path / "registry.json"
    original, trial = trial_tree(path)
    stale = PolicyRegistry.load(path)
    assert original.snapshot() == stale.snapshot()
    original.promote(trial, parent="R0", evidence={})
    original.save(path)
    with pytest.raises(ValueError, match="conflict"):
        stale.save(path)
    assert PolicyRegistry.load(path).snapshot() == original.snapshot()


def test_tampered_trial_cannot_activate(tmp_path):
    path = tmp_path / "registry.json"
    _, trial = trial_tree(path)
    data = json.loads(path.read_text())
    data["versions"][trial]["policy"]["search"]["mode"] = "changed"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        PolicyRegistry.load(path)


def test_cli_preserves_history_and_never_invents_a_root(tmp_path):
    path = tmp_path / "registry.json"
    args = ["rollback", "--registry", str(path), "--to"]
    assert rsi_eval.main([*args, "absent"]) != 0
    assert not path.exists()
    _, trial = trial_tree(path)
    old = path.read_bytes()
    assert rsi_eval.main([*args, trial]) != 0
    assert path.read_bytes() == old
    assert rsi_eval.main([*args, "R0"]) == 0
    assert trial in PolicyRegistry.load(path).versions


def test_restore_rechecks_accepted_receipt_and_recovers_bindings(tmp_path):
    path = tmp_path / "registry.json"
    initial = dict(index="i0", templates="t0", cache_namespace="ns0")
    updated = dict(index="i1", templates="t1", cache_namespace="ns1")
    trusted = {}
    reg = PolicyRegistry(initial_id="R0", initial_policy={}, initial_bindings=initial, receipt_lookup=trusted.get)
    patch = PolicyPatch("auto", "R0", "search", {"mode":"legacy"}, {"mode":"probe"},
                        ["e1"], "metric", "counter", ["search"], "R0", "agent")
    trial = reg.materialize_isolated(patch, memory="M1", bindings=updated)["version_id"]
    trusted["r1"] = dict(status="passed", evidence_kind="live", evaluator_receipt=dict(
        schema_version="rsi.evaluator-receipt.v1", receipt_id="r1", evaluator_id="independent-evaluator",
        parent="R0", trial=trial, protocol_digest="p", raw_stats_digest="s", decision="promote", sealed=True))
    assert reg.promote(trial, parent="R0", evidence=trusted["r1"])["status"] == "promoted"
    reg.save(path)
    with pytest.raises(ValueError, match="receipt"):
        PolicyRegistry.load(path, receipt_lookup=lambda key: None)
    restored = PolicyRegistry.load(path, receipt_lookup=trusted.get)
    assert restored.current()["bindings"] == updated
    assert restored.rollback("R0")["memory"] == "M0"
    restored.save(path)
    assert PolicyRegistry.load(path, receipt_lookup=trusted.get).current()["bindings"] == initial
