import json
from pathlib import Path

from rsi_kernel_agent.loop.templates import audit_template_queue


def report(path, kernel, options):
    path.write_text(json.dumps({"schema_version": 1, "kernel": kernel, "options": options}))


def option(name, available, jobs=None):
    return {"id": name, "template_available": available, "measured_jobs": jobs or [],
            "ops": ["fold"], "method": {"method_id": "method:" + name},
            "modification": {"target": "kernel"}, "risks": ["rounding"],
            "reasons": ["history"]}


def test_real_reports_are_partitioned_without_inventing_candidates(tmp_path):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    report(a, "gqa_fwd", [option("rewrite-a", False), option("rewrite-b", True, ["job-1"])])
    report(b, "mla_decode", [option("rewrite-c", False)])
    result = audit_template_queue([a, b])
    assert result["status"] == "passed"
    assert result["counts"] == {"reports": 2, "candidates": 3, "template_available": 1,
                                 "needs_implementation": 2, "measured": 1}
    assert [row["candidate_id"] for row in result["implementation_queue"]] == ["rewrite-a", "rewrite-c"]
    assert all(row["status"] == "needs_implementation" for row in result["implementation_queue"])
    assert all(row["source_sha256"] for row in result["all_items"])
    assert all("source" in row and "method_id" in row for row in result["implementation_queue"])


def test_missing_template_audit_rejects_ambiguous_or_implicit_status(tmp_path):
    path = tmp_path / "bad.json"
    report(path, "gqa_fwd", [option("rewrite-a", None)])
    try:
        audit_template_queue([path])
    except ValueError as exc:
        assert "template_available" in str(exc)
    else:
        raise AssertionError("implicit template status was accepted")


def test_cli_audits_frozen_r10_reports(tmp_path):
    from tools import rsi_loop
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    report(a, "gqa_fwd", [option("rewrite-a", False)])
    report(b, "mla_fwd", [option("rewrite-b", True, ["job-1"])])
    out = tmp_path / "audit.json"
    assert rsi_loop.main(["template-audit", "--reports", str(a), str(b), "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["counts"]["needs_implementation"] == 1
    assert result["implementation_queue"][0]["candidate_id"] == "rewrite-a"


def test_real_admission_method_shape_and_same_kernel_duplicates_are_rejected(tmp_path):
    path = tmp_path / "real.json"
    row = option("rewrite-a", False)
    row.pop("method")
    row["admission"] = {"method": {"method_id": "method:real"}}
    report(path, "gqa_fwd", [row])
    result = audit_template_queue([path])
    assert result["implementation_queue"][0]["method_id"] == "method:real"
    duplicate = tmp_path / "duplicate.json"
    report(duplicate, "gqa_fwd", [option("rewrite-a", False)])
    try:
        audit_template_queue([path, duplicate])
    except ValueError as exc:
        assert "duplicate candidate" in str(exc)
    else:
        raise AssertionError("same candidate was accepted twice")


def test_same_name_different_kernel_and_standalone_audit_preserves_checkpoint(tmp_path):
    from tools import rsi_loop
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    report(a, "gqa_fwd", [option("rewrite-fold", False)])
    report(b, "mla_decode", [option("rewrite-fold", False)])
    stage = tmp_path / "S1"
    stage.mkdir()
    progress = stage / "progress.json"
    progress.write_text('{"commands":["previous"],"status":"blocked"}')
    out = stage / "audit.json"
    assert rsi_loop.main(["template-audit", "--reports", str(a), str(b), "--out", str(out)]) == 0
    assert len(json.loads(out.read_bytes())["implementation_queue"]) == 2
    assert json.loads(progress.read_bytes()) == {"commands": ["previous"], "status":"blocked"}
    assert not (stage / "S1").exists()


def test_missing_template_plan_ranks_once_and_records_all_dispositions(tmp_path):
    from tools import rsi_loop
    source = tmp_path / "research.json"
    one = option("rewrite-fold", False)
    two = dict(option("rewrite-fold-peel", False), ops=["fold", "peel"], priority=9)
    for row in (one, two):
        row.update(derivation={"normal_form":"O=N/Z", "exclusions":["Z=0"]},
                   checks={"failures":0, "rounded_failures":0, "negative_controls":1})
    report(source, "gqa_fwd", [two, one, option("rewrite-a",True,["1211"])])
    data=json.loads(source.read_bytes())
    data["decision"]={"parent_run":"parent", "job_id":"1419", "workload_id":"q"}
    source.write_text(json.dumps(data))
    out = tmp_path / "queued"
    assert rsi_loop.main(["plan","--profile","missing-template","--reports",str(source),"--out",str(out)])==0
    plan=json.loads((out/"manifest.json").read_bytes())
    assert plan["ready"] is False and not plan["device_submitted"]
    assert len(plan["selected"])==1 and plan["selected"][0]["candidate_id"]=="rewrite-fold"
    assert len(plan["all_items"])==3 and all(x["reason_codes"] for x in plan["all_items"])
    assert plan["selected"][0]["formula"]=="O=N/Z"
    assert rsi_loop.main(["verify-plan","--plan",str(out/"manifest.json"),"--require-ready"])==3


def test_missing_template_queue_without_evidence_cannot_rank(tmp_path):
    path=tmp_path/"incomplete.json"
    report(path,"gqa_fwd",[option("candidate", False)])
    assert audit_template_queue([path])["selected"]==[]
