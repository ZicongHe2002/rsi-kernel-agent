"""Only in-memory test doubles stand in for the evaluator filesystem."""
import json
import time
from pathlib import Path

import pytest

from rsi_kernel_agent.evaluation import sealed
from rsi_kernel_agent.evaluation.experiment import digest
from rsi_kernel_agent.evaluation.pilot import PilotConfig, expand_selection
from rsi_kernel_agent.loop.policy import PolicyRegistry
from tools import rsi_eval


def setup_trial(tmp_path):
    path = tmp_path / "registry.json"
    registry = PolicyRegistry(initial_id="R0", initial_policy={"mode": "legacy"})
    trial = registry.epoch([dict(id="x", kind="prediction_error", refs=["training"])],
                           expected_metric="covered_pairs")["version_id"]
    registry.save(path)
    plan = expand_selection(PilotConfig.from_dict(json.loads(Path("configs/rsi_loop/pilot.json").read_bytes())))
    return path, plan, trial


def test_export_request_contains_no_training_answers_or_private_cases(tmp_path):
    path, plan, trial = setup_trial(tmp_path)
    assert hasattr(sealed, "selection_request")
    request = sealed.selection_request(plan, PolicyRegistry.load(path), parent="R0", trial=trial)
    assert request["protocol_digest"] == plan["protocol_digest"]
    assert request["counts"]["total_events"] == 5760
    assert request["memory"] == "M1" and request["expected_metric"] == "covered_pairs"
    assert request["trial"] == trial and request["parent"] == "R0"
    assert not any(k in json.dumps(request) for k in ("training", "private_inputs", "trigger_refs"))
    before=path.read_bytes()
    assert rsi_eval.main(["epoch", "--backend", "live", "--registry", str(path), "--trial", trial,
                          "--out", str(tmp_path)]) == 3
    assert json.loads((tmp_path/"selection-request.json").read_bytes()) == request
    assert path.read_bytes() == before


def make_export(path, plan, trial):
    registry=PolicyRegistry.load(path)
    request=sealed.selection_request(plan,registry,parent="R0",trial=trial)
    bindings={k:digest(["test", k]) for k in sealed.BINDINGS}
    bindings.update(policies=request["policies_digest"], protocol=plan["protocol_digest"])
    frozen=dict(suite="selection",evaluator_id="independent-test",parent="R0",trial=trial,
                protocol_digest=plan["protocol_digest"],request_digest=digest(request),bindings=bindings)
    aggregate=dict(schema="rsi.aggregate.v1",frozen_digest=digest(frozen),sealed=True,evidence_kind="live",
                   raw_stats_digest=digest("test-stats"),decision="retain",status="scored",primary_speedup=1.04,
                   usage={k:plan["counts"][k] for k in ("proposals","search_events","private_events","total_events")})
    gates=dict(aa_passed=True,behavior_changed=True,retention_passed=True,isolation_passed=True,
               budget_passed=True,numeric_failures=0,failed_submissions=0,worst_p50_regression=.03,
               worst_p90_regression=.05)
    now=int(time.time())
    receipt=dict(schema_version="rsi.evaluator-receipt.v1",receipt_id="test-receipt",evaluator_id=frozen["evaluator_id"],
                 parent="R0",trial=trial,protocol_digest=plan["protocol_digest"],raw_stats_digest=aggregate["raw_stats_digest"],
                 decision="promote",sealed=True,issued_at=now-10,expires_at=now+1000,gates=gates,
                 frozen_digest=digest(frozen),aggregate_digest=digest(aggregate))
    return frozen,aggregate,receipt


def expose(monkeypatch, frozen, aggregate, receipt):
    config=dict(frozen=frozen,aggregate="/aggregate",aggregate_digest=digest(aggregate),receipt="/decision",
                receipt_digest=digest(receipt))
    store={"/runtime":config,"/aggregate":aggregate,"/decision":receipt}
    monkeypatch.setattr(sealed,"protected_json",lambda name:store[str(name)])
    return store


def run_epoch(path, trial):
    return rsi_eval.main(["epoch","--registry",str(path),"--parent","R0","--trial",trial,"--backend","live",
                          "--runtime","/runtime","--out",str(path.parent)])


def test_one_shot_selection_and_authenticated_rollback(tmp_path, monkeypatch):
    path,plan,trial=setup_trial(tmp_path)
    frozen,aggregate,receipt=make_export(path,plan,trial)
    expose(monkeypatch,frozen,aggregate,receipt)
    assert run_epoch(path,trial)==0
    assert json.loads(path.read_bytes())["current"]==trial
    saved=path.read_bytes()
    assert run_epoch(path,trial)==3 and path.read_bytes()==saved
    assert rsi_eval.main(["rollback","--registry",str(path),"--runtime","/runtime","--to","R0"])==0
    assert json.loads(path.read_bytes())["current"]=="R0"
    assert run_epoch(path,trial)==3


@pytest.mark.parametrize("fault", ["wrong_parent","frozen","expired","future","stats","speed","budget","aa",
                                    "behavior","isolation","retention","p50","p90","missing","numeric","synthetic",
                                    "tamper","private","usage","root"])
def test_bad_authority_inputs_never_mutate_registry(tmp_path, monkeypatch, fault):
    path,plan,trial=setup_trial(tmp_path)
    frozen,aggregate,receipt=make_export(path,plan,trial)
    if fault=="wrong_parent": receipt["parent"]="wrong"
    if fault=="frozen": frozen["bindings"]["memory"]=digest("other")
    if fault=="expired": receipt["expires_at"]=int(time.time())-1
    if fault=="future": receipt["issued_at"]=int(time.time())+100
    if fault=="stats": receipt["raw_stats_digest"]=digest("different")
    if fault=="speed": aggregate["primary_speedup"]=1.019
    if fault=="budget": receipt["gates"]["budget_passed"]=False
    if fault=="aa": receipt["gates"]["aa_passed"]=False
    if fault=="behavior": receipt["gates"]["behavior_changed"]=False
    if fault=="isolation": receipt["gates"]["isolation_passed"]=False
    if fault=="retention": receipt["gates"]["retention_passed"]=False
    if fault=="p50": receipt["gates"]["worst_p50_regression"]=.031
    if fault=="p90": receipt["gates"]["worst_p90_regression"]=.051
    if fault=="missing": receipt["gates"]["failed_submissions"]=1
    if fault=="numeric": receipt["gates"]["numeric_failures"]=True
    if fault=="synthetic": aggregate["evidence_kind"]="synthetic"
    if fault=="private": receipt["answers"]=["private"]
    if fault=="usage": aggregate["usage"].update(search_events=2559,total_events=5759)
    if fault=="root":
        data=json.loads(path.read_bytes())
        for row in data["versions"].values(): row["policy"]["mode"]="changed"
        path.write_text(json.dumps(data))
    receipt["aggregate_digest"]=digest(aggregate)
    store=expose(monkeypatch,frozen,aggregate,receipt)
    if fault=="tamper": store["/runtime"]["receipt_digest"]=digest("wrong")
    before=path.read_bytes()
    assert run_epoch(path,trial)==3
    assert path.read_bytes()==before
    assert "answers" not in (tmp_path/"epoch.json").read_text()


def test_trusted_retain_is_terminal_without_promoting(tmp_path,monkeypatch):
    path,plan,trial=setup_trial(tmp_path)
    frozen,aggregate,receipt=make_export(path,plan,trial)
    aggregate["primary_speedup"]=.97
    receipt.update(decision="retain",aggregate_digest=digest(aggregate))
    expose(monkeypatch,frozen,aggregate,receipt)
    assert run_epoch(path,trial)==0
    registry=PolicyRegistry.load(path)
    assert registry.current()["id"]=="R0"
    assert registry.versions[trial]["status"]=="rejected"
    assert registry.rejections[-1]["verdict"]["reason"]=="independent_evaluator_retain"
    assert run_epoch(path,trial)==3


def pilot_case(path,plan,trial,store):
    from rsi_kernel_agent.evaluation.pilot import expand_pilot
    pilot=expand_pilot(PilotConfig.from_dict(json.loads(Path("configs/rsi_loop/pilot.json").read_bytes())))
    manifest=path.parent/"pilot.json"
    manifest.write_text(json.dumps(dict(pilot,backend="live",suite="pilot-3arm",evidence_kind="live",ready=False)))
    bindings={k:digest(k) for k in sealed.BINDINGS}
    bindings.update(protocol=pilot["protocol_digest"],policies=store["/runtime"]["frozen"]["bindings"]["policies"])
    frozen=dict(suite="pilot-3arm",evaluator_id="independent-test",parent="R0",trial=trial,
                protocol_digest=pilot["protocol_digest"],bindings=bindings,selection_digest=digest(store["/decision"]))
    result=dict(schema="rsi.aggregate.v1",sealed=True,evidence_kind="live",frozen_digest=digest(frozen),
                raw_stats_digest=digest("trial-stats"),decision="retain",status="scored",primary_speedup=1.01,
                usage={k:pilot["counts"][k] for k in ("proposals","search_events","private_events","total_events")})
    store["/pilot"]=dict(frozen=frozen,aggregate="/pilot-result",aggregate_digest=digest(result),selection_runtime="/runtime")
    store["/pilot-result"]=result
    return ["evaluate","--plan",str(manifest),"--backend","live","--runtime","/pilot","--out",str(path.parent)]


def test_live_pilot_requires_the_registered_accepted_policy_even_with_sealed_table(tmp_path,monkeypatch):
    path,plan,trial=setup_trial(tmp_path)
    store=expose(monkeypatch,*make_export(path,plan,trial))
    args=pilot_case(path,plan,trial,store)
    assert rsi_eval.main(args)==3
    args += ["--registry",str(path)]
    assert rsi_eval.main(args)==3
    assert run_epoch(path,trial)==0
    assert rsi_eval.main(args)==0
    assert json.loads((tmp_path/"evaluation.json").read_bytes())["primary_speedup"]==1.01
    frozen=store["/pilot"]["frozen"]
    frozen["selection_digest"]=digest("wrong")
    store["/pilot-result"]["frozen_digest"]=digest(frozen)
    store["/pilot"]["aggregate_digest"]=digest(store["/pilot-result"])
    assert rsi_eval.main(args)==3


def test_invalid_runtime_never_imports_a_fixture_as_live(tmp_path):
    path,plan,trial=setup_trial(tmp_path)
    config=tmp_path/"self.json"
    config.write_text(json.dumps({"evaluator_id":"outsider", "sealed":True}))
    assert rsi_eval.main(["epoch","--backend","live","--parent","R0","--trial",trial,"--registry",str(path),
                          "--runtime",str(config),"--out",str(tmp_path)])==3
    assert PolicyRegistry.load(path).current()["id"]=="R0"
