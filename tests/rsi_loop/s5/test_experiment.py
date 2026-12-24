import json
import os
from pathlib import Path
import sys
import pytest
from rsi_kernel_agent.evaluation.pilot import PilotConfig, expand_pilot, expand_selection


def plan(suite="pilot-3arm"):
    config = PilotConfig.from_dict(json.loads(Path("configs/rsi_loop/pilot.json").read_bytes()))
    return (expand_pilot if suite == "pilot-3arm" else expand_selection)(config)


def case(suite="pilot-3arm", **kwargs):
    from rsi_kernel_agent.evaluation.rehearsal import make_table
    manifest = plan(suite)
    return manifest, make_table(manifest, **kwargs)


@pytest.mark.parametrize("suite,n", [("selection",5760), ("pilot-3arm",16640)])
def test_e01_entire_protocol_in_worker(suite,n):
    from rsi_kernel_agent.evaluation.runner import evaluate_fixture
    response = evaluate_fixture(*case(suite))
    assert response["worker_pid"] != os.getpid()
    assert response["status"] == "scored" and response["evidence_kind"] == "synthetic"
    assert response["usage"]["total_events"] == n
    assert response["decision"] == "retain" and "evaluator_receipt" not in response
    assert response["primary_speedup"] == pytest.approx(1.0)
    if sys.platform.startswith("linux"):
        assert response["filesystem_probe"] == "denied"


def test_e02_no_extra_slots_after_failure_duplicate_timeout():
    from rsi_kernel_agent.evaluation.experiment import score_experiment
    p,t = case()
    for i, failure in enumerate(("compile_failed", "duplicate", "timeout")):
        t["searches"][i]["slots"][0].update(status=failure, events=0)
    result = score_experiment(p,t)
    assert result["usage"]["proposals"] == 192 and result["usage"]["total_events"] == 16580
    assert result["slot_status"]["measured"] == 189
    t["searches"][0]["slots"].append(t["searches"][0]["slots"][0])
    with pytest.raises(ValueError):
        score_experiment(p,t)


@pytest.mark.parametrize("fault",["scope", "swap", "reverse", "missing", "cache", "future", "tamper", "windows", "drift", "duplicate", "memory", "extra", "same_input"])
def test_e03_e04_e05_e08_invalid_experiment_returns_no_score(fault):
    from rsi_kernel_agent.evaluation.experiment import score_experiment
    p,t = case()
    s=t["searches"]
    blocks=t["blocks"]
    w=blocks[0]["sweeps"]
    if fault=="scope": w[0][1]["scope"]="host"
    if fault=="swap": w[0][1]["program"]=w[0][3]["program"]
    if fault=="reverse": w[1]=w[0]
    if fault=="missing": t["searches"].pop()
    if fault=="cache": s[1]["cache"]=s[0]["cache"]
    if fault=="future": t["splits"][0]["future_run"]=True
    if fault=="tamper": s[0]["submission"]["source"]="modified"
    if fault=="windows": w[1].append(w[1][0])
    if fault=="drift": w[1][0]["samples_ps"]=[110]*20
    if fault=="duplicate": blocks[1]=blocks[0]
    if fault=="memory": s[0]["memory"]="M1"
    if fault=="extra": t["blocks"].append(blocks[0])
    if fault=="same_input": blocks[1]["input_digest"]=blocks[0]["input_digest"]
    with pytest.raises(ValueError): score_experiment(p,t)


def test_e05_no_submission_numeric_failure_and_regression():
    from rsi_kernel_agent.evaluation.experiment import score_experiment
    p,t = case(delays={"A":100,"B":100,"C":120})
    t["searches"][0]["submission"]=None
    with pytest.raises(ValueError,match="identity"):
        score_experiment(p,t)
    for block in t["blocks"][:2]:
        for sweep in block["sweeps"]:
            for window in sweep:
                if window["arm"] == "A":
                    window["program"]=block["parent_program"]
                    window["samples_ps"]=[100]*20
    t["blocks"][0]["correct"]["C"]=False
    result=score_experiment(p,t)
    assert result["failed_submissions"] == 1 and result["numeric_failures"] == 1
    assert result["primary_speedup"] < 1 and not result["gates_passed"]


def test_e06_common_weighted_scale_not_mean_of_percentages():
    from rsi_kernel_agent.evaluation.experiment import score_experiment
    p,t=case(delays={"A": [10,90], "B": [10,90], "C": [5,100]})
    r=score_experiment(p,t)
    assert r["primary_speedup"] == pytest.approx(10/10.5)
    assert len(r["contrasts"]["C_vs_B"]["leave_family_out"]) == 4


def test_e07_memory_only_and_e09_forgetting_cannot_pass_policy_gate():
    from rsi_kernel_agent.evaluation.experiment import score_experiment
    p,t=case(delays={"A":120,"B":100,"C":100})
    r=score_experiment(p,t)
    assert r["contrasts"]["B_vs_A"]["speedup"] == pytest.approx(1.2)
    assert r["primary_speedup"] == pytest.approx(1) and not r["gates_passed"]
    p,t=case(delays={"A":100,"B":100,"C":88})
    t["generations"]=[dict(old_score=1,new_score=1),dict(old_score=1,new_score=.8)]
    assert not score_experiment(p,t)["gates_passed"]
