import pytest
from rsi_kernel_agent.loop.policy import PolicyRegistry


def test_filter_unbound_future_and_non_research_data():
    from rsi_kernel_agent.loop.diagnosis import diagnose
    for bad in [dict(group="selection"), dict(created=5), dict(confirmation=True), dict(status="confirmed"), dict(raw_stats_digest="")]:
        with pytest.raises(ValueError):
            diagnose([bad], cutoff=5)


def test_probe_policy_uses_only_prediction_matrix_and_no_repeated_updates():
    from rsi_kernel_agent.loop.diagnosis import choose_probes
    matrix = {"a": "000", "b": "000", "c": "011", "d": "101"}
    reg = PolicyRegistry(initial_id="R0", initial_policy={})
    facts = [dict(kind="prediction_error", id=k, refs=[k + "-src"]) for k in ["z", "a"]]
    trial = reg.epoch(facts, expected_metric="covered_pairs")
    assert trial["trigger_refs"] == ["a", "a-src", "z", "z-src"]
    assert reg.epoch(facts[::-1], expected_metric="covered_pairs")["reason"] == "duplicate"
    assert choose_probes(reg.current()["policy"], matrix, 2)["covered_pairs"] == 0
    policy = reg.snapshot()["versions"][trial["version_id"]]["policy"]
    assert choose_probes(policy, matrix, 2)["covered_pairs"] == 3
    assert reg.current()["id"] == "R0"
