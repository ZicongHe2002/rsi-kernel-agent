import json
from pathlib import Path
import pytest
from tools import rsi_eval
from rsi_kernel_agent.evaluation.pilot import PilotConfig, expand_selection


def selection():
    return expand_selection(PilotConfig.from_dict(json.loads(Path("configs/rsi_loop/pilot.json").read_bytes())))


def test_declaring_own_results_sealed_is_insufficient(tmp_path):
    from rsi_kernel_agent.evaluation.sealed import read_aggregate
    path=tmp_path/"self.json"
    path.write_text(json.dumps(dict(sealed=True,evaluator_id="external",evidence_kind="live")))
    path.chmod(0o444)
    try:
        with pytest.raises(PermissionError):
            read_aggregate(path,selection())
    finally:
        path.chmod(0o644)


def test_aggregate_bound_to_external_freeze_and_no_private_answers():
    from rsi_kernel_agent.evaluation.sealed import validate_aggregate
    from rsi_kernel_agent.evaluation.experiment import digest
    p=selection()
    frozen=dict(suite="selection",protocol_digest=p["protocol_digest"],evaluator_id="external",parent="R0",trial="Rtrial",
                bindings={k:digest(k) for k in ("protocol","tasks","executor","memory","policies","resources","corpus","templates","model","calibration")})
    raw=dict(schema="rsi.aggregate.v1",frozen_digest=digest(frozen),sealed=True,evidence_kind="live",raw_stats_digest="0"*64,
             decision="retain",status="scored",primary_speedup=.99,usage=dict(search_events=2560,private_events=3200,total_events=5760,proposals=64))
    assert validate_aggregate(p, frozen, raw)["primary_speedup"] == .99
    for change in (dict(sealed=False),dict(evidence_kind="synthetic"),dict(decision="promote"),dict(private_inputs=[1]),
                   dict(frozen_digest="wrong"),dict(primary_speedup=float("nan")),dict(usage={})):
        with pytest.raises(ValueError): validate_aggregate(p,frozen,{**raw,**change})
    with pytest.raises(ValueError): validate_aggregate(p,{**frozen,"trial":"R0"},raw)


def test_cli_fixture_uses_isolated_process_and_invalid_plan_blocks(tmp_path):
    path=tmp_path/"manifest.json"
    plan=dict(selection(),backend="fixture",evidence_kind="synthetic",suite="selection",ready=True)
    path.write_text(json.dumps(plan))
    command=["evaluate","--backend","fixture","--plan",str(path),"--out",str(tmp_path)]
    assert rsi_eval.main(command)==0
    result=json.loads((tmp_path/"evaluation.json").read_bytes())
    assert result["status"]=="scored" and result["usage"]["total_events"]==5760
    assert rsi_eval.main([*command,"--backend","live"]) != 0
    plan["private"][1]["windows"]=plan["private"][0]["windows"]
    path.write_text(json.dumps(plan))
    assert rsi_eval.main(command)!=0
