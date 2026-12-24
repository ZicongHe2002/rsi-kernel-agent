"""S0-S5 RSI loop CLI with an explicit, fail-closed Method1 boundary."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + chr(10), encoding="utf-8")
    temp.replace(path)
    return path


def stage_report(root: Path, stage: str, *, status: str, commands=None, tests=None,
                 evidence=None, remaining=None, checkpoint=None, columns=None) -> None:
    payload = {"stage": stage, "created_utc": datetime.now(timezone.utc).isoformat(), "status": status,
               "commands": commands or [], "tests": tests or [], "evidence": evidence or [],
               "remaining": remaining or [], "checkpoint": checkpoint or str(root),
               "columns": columns or {"code": status, "unit_tests": "not_run", "replay": "not_run",
                                      "integration": "not_run", "live": "not_run", "independent_eval": "not_run"}}
    (root / stage).mkdir(parents=True, exist_ok=True)
    write_json(root / stage / "progress.json", payload)
    lines = [f"# {stage} stage report", "", f"- status: `{status}`", f"- checkpoint: `{payload['checkpoint']}`", "", "## Columns"]
    lines += [f"- {key}: `{value}`" for key, value in payload["columns"].items()]
    for title, key in (("Commands", "commands"), ("Tests", "tests"), ("Evidence", "evidence"), ("Remaining", "remaining")):
        lines += ["", f"## {title}"] + ([f"- {item}" for item in payload[key]] or ["- none"])
    (root / stage / "stage-report.md").write_text(chr(10).join(lines) + chr(10), encoding="utf-8")


def cmd_inventory(args):
    from rsi_kernel_agent.loop.inventory import build_inventory
    result = build_inventory(args.root or ROOT, args.out)
    status = result["status"]
    stage_report(Path(args.out).parent if Path(args.out).name == "inventory" else Path(args.out), "S0",
                 status=status, commands=["python tools/rsi_loop.py inventory"],
                 tests=["bounded inventory scan", "repo-map written"], evidence=[str(Path(args.out) / "inventory.json")],
                 remaining=["historical archive replay"], checkpoint=str(args.out),
                 columns={"code": "passed", "unit_tests": "not_run", "replay": "not_run", "integration": "not_run", "live": "not_run", "independent_eval": "not_run"})
    print(json.dumps(result, ensure_ascii=False, indent=2)); return 0 if status in {"passed", "degraded"} else 3


def cmd_replay(args):
    from rsi_kernel_agent.loop.inventory import replay_history
    result = replay_history(args.root or ROOT, args.suite, actual_if_present=args.actual_if_present,
                            require_archives=args.require_archives)
    out = Path(args.out) if args.out else ROOT / ".artifacts" / "rsi-loop" / "replay"
    effects = result["details"].get("flex1451", {}).pop("effects", [])
    if effects:
        export = out / "method-effects.v2.json"
        write_json(export, effects)
        if load_json(export) != effects:
            raise ValueError("method effect readback failed")
        result["effects_sha256"] = hashlib.sha256(export.read_bytes()).hexdigest()
    write_json(out / f"{args.suite}.json", result)
    stage_report(out.parent, "S0", status=result["status"],
                 commands=[f"python tools/rsi_loop.py replay --suite {args.suite}"],
                 tests=["archive identity", "raw-window statistics"], evidence=result["present_archives"],
                 remaining=result["missing_archives"] + [key for key, item in result["details"].items() if item["status"] != "passed"], checkpoint=str(out),
                 columns={"code": "passed", "unit_tests": "not_run", "replay": result["status"], "integration": "not_run", "live": "not_run", "independent_eval": "not_run"})
    print(json.dumps(result, ensure_ascii=False, indent=2)); return result["exit_code"]


def make_plan(args):
    if args.profile == "missing-template":
        from rsi_kernel_agent.loop.templates import implementation_plan
        reports = args.reports or sorted((ROOT / ".artifacts/tpu-campaign-20261214/web-research/1419").glob("*/*/research.json"))
        if not reports:
            print(json.dumps({"status": "blocked", "reason": "frozen_research_reports_required"}))
            return 3
        result = implementation_plan(reports)
        write_json(Path(args.out) / "manifest.json", result)
        print(json.dumps({"counts": result["counts"], "ready": False, "selected": [
            [row["kernel"], row["candidate_id"]] for row in result["selected"]]}, indent=2))
        return 0
    from rsi_kernel_agent.loop.flex import build_flex_plan
    plan = build_flex_plan(profile=args.profile, include_mla_decode=args.include_mla_decode)
    plan["created_utc"] = datetime.now(timezone.utc).isoformat(); plan["source_root"] = str(ROOT)
    if args.runtime:
        runtime = load_json(args.runtime); plan["runtime"] = runtime
        plan["missing_dependencies"] = [key for key in ("client", "plan", "source", "reports", "state") if not runtime.get(key)]
        plan["ready"] = not plan["missing_dependencies"] and bool(runtime.get("ready", False))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True); write_json(out / "manifest.json", plan)
    stage = "S2" if args.profile.startswith("flex") else "S1"
    stage_report(out.parent, stage, status="passed" if plan["ready"] else "blocked",
                 commands=[f"python tools/rsi_loop.py plan --profile {args.profile}"],
                 tests=["plan expansion is offline", "Flex and MLA Decode contracts are explicit"],
                 evidence=[str(out / "manifest.json")], remaining=plan.get("missing_dependencies", []), checkpoint=str(out))
    print(json.dumps(plan, ensure_ascii=False, indent=2)); return 0


def _validate_manifest(plan: Mapping[str, Any]) -> list[str]:
    from rsi_kernel_agent.loop.flex import build_flex_plan
    errors = []
    try:
        expected = build_flex_plan(profile=plan.get("profile"), include_mla_decode=any(
            arm["family"] == "mla_decode" for arm in plan["arms"]))
    except (ValueError, KeyError, TypeError):
        return ["invalid_profile_or_arms"]
    for key in ("arms", "ablation_grid", "windows", "budget", "contract", "selected_layouts",
                "layout_catalog", "predictions", "seed", "screen", "schema_version"):
        if plan.get(key) != expected[key]:
            errors.append("mismatch:" + key)
    if errors:
        return errors
    if plan.get("schema_version") not in {"rsi.loop.plan.v1", "rsi.loop.plan.v2"}: errors.append("manifest_schema")
    if not isinstance(plan.get("arms"), list) or not plan["arms"]: errors.append("missing_arms")
    for arm in plan.get("arms", []):
        if not arm.get("family") or not arm.get("name") or not arm.get("locator"): errors.append("arm_identity")
        if arm.get("family") == "mla_decode" and arm.get("scope") != "public_call": errors.append("mla_scope")
        if arm.get("family") == "flex_packed" and arm.get("scope") != "main_kernel": errors.append("flex_scope")
    if not isinstance(plan.get("budget"), dict) or int(plan["budget"].get("total_events", 0)) <= 0: errors.append("budget")
    if plan.get("predictions_frozen") is not True: errors.append("predictions_not_frozen")
    return sorted(set(errors))


def verify_plan(args):
    plan = load_json(args.plan)
    if plan.get("profile") == "missing-template":
        from rsi_kernel_agent.loop.templates import implementation_plan
        try:
            valid = plan == implementation_plan([r["path"] for r in plan["reports"]])
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            valid = False
        print(json.dumps({"valid": valid, "ready": False, "status": "blocked",
                          "reason": "source_synthesis_required" if valid else "research_snapshot_changed"}))
        return 0 if valid and not args.require_ready else 3
    errors = _validate_manifest(plan)
    runtime = load_json(args.runtime) if args.runtime else plan.get("runtime", {})
    missing = []
    if not isinstance(runtime, dict):
        errors.append("runtime_not_object"); runtime = {}
    for key in ("client", "plan", "source", "reports", "state"):
        value = runtime.get(key)
        if not value: missing.append(key); continue
        if not Path(value).exists(): missing.append(key + ":missing_path")
    client_hash_ok = False; method1_ok = False
    if runtime.get("client") and Path(runtime["client"]).is_file():
        digest = hashlib.sha256(Path(runtime["client"]).read_bytes()).hexdigest()
        try:
            from tools import tpu_method1
            client_hash_ok = digest == tpu_method1.CLIENT_SHA
        except Exception:
            client_hash_ok = False
        if not client_hash_ok: errors.append("unreviewed_method1_client")
    if runtime.get("plan") and runtime.get("source") and Path(runtime["plan"]).is_file() and Path(runtime["source"]).is_dir():
        try:
            from tools import tpu_method1
            method1_plan = load_json(runtime["plan"]); tpu_method1.validate(method1_plan, Path(runtime["source"]))
            method1_ok = True
        except Exception as exc:
            errors.append("method1_contract:" + type(exc).__name__)
    if runtime.get("ready") is not True: errors.append("runtime_not_ready")
    for key in ("pool", "resource", "budget_digest", "timeout_seconds"):
        if not runtime.get(key): errors.append("runtime_binding:" + key)
    ready = not missing and not errors and client_hash_ok and method1_ok
    result = {"status": "passed" if ready else "blocked", "ready": ready, "missing": missing, "errors": errors,
              "checks": {"loop_manifest": not _validate_manifest(plan), "client_hash": client_hash_ok, "method1_contract": method1_ok},
              "submit_via": "method1", "plan": str(args.plan)}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if ready or not args.require_ready else 3


def execute(args):
    plan = load_json(args.plan)
    root = Path(args.out or Path(args.plan).parent / "runs" / datetime.now().strftime("%Y%m%dT%H%M%S")); root.mkdir(parents=True, exist_ok=True)
    if args.backend == "fixture":
        events = [{"seq": index, "idempotency_key": f"fixture:{arm['family']}:{arm['name']}",
                   "arm": arm["name"], "family": arm["family"], "state": "planned",
                   "evidence_kind": "synthetic", "status": "not_run"} for index, arm in enumerate(plan.get("arms", []))]
        (root / "events.jsonl").write_text(chr(10).join(json.dumps(x, sort_keys=True) for x in events) + chr(10), encoding="utf-8")
        receipt = {"status": "not_run", "backend": "fixture", "evidence_kind": "synthetic",
                   "decision": "inconclusive", "events": len(events), "device_submitted": False, "plan": str(args.plan),
                   "reason": "fixture_backend_does_not_claim_device_execution"}
        write_json(root / "receipt.json", receipt)
        stage_report(root.parent, "S1", status="not_run", commands=["rsi_loop execute --backend fixture"],
                     tests=["isolated event ledger"], evidence=[str(root / "receipt.json")],
                     remaining=["Method1 live run"], checkpoint=str(root))
        print(json.dumps(receipt, indent=2)); return 0
    runtime = load_json(args.runtime) if args.runtime else plan.get("runtime", {})
    verify_args = argparse.Namespace(plan=args.plan, runtime=args.runtime, require_ready=True)
    if verify_plan(verify_args) != 0: return 3
    cmd = [sys.executable, str(ROOT / "tools" / "tpu_method1.py"), "--plan", runtime["plan"],
           "--source", runtime["source"], "--reports", runtime["reports"], "--state", runtime["state"],
           "--client", runtime["client"], "--submit"]
    if args.wait: cmd.append("--wait")
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    write_json(root / "method1-result.json", {"returncode": result.returncode, "stdout_lines": len(result.stdout.splitlines()),
                                                "stderr_lines": len(result.stderr.splitlines())})
    receipt = {"status": "submitted" if result.returncode == 0 else "failed", "backend": "live",
               "evidence_kind": "live", "device_submitted": result.returncode == 0, "command": cmd,
               "returncode": result.returncode, "state": runtime["state"], "plan": str(args.plan)}
    state_submission = Path(runtime["state"]) / "submission.json"
    if state_submission.exists():
        remote = load_json(state_submission); receipt["job_id"] = remote.get("job_id"); receipt["job_name"] = remote.get("job_name")
    write_json(root / "receipt.json", receipt)
    stage_report(root.parent, "S1", status=receipt["status"], commands=[" ".join(cmd)],
                 tests=["Method1 preflight, seal, upload and submission"], evidence=[str(root / "receipt.json")],
                 remaining=[] if result.returncode == 0 else ["inspect Method1 state"], checkpoint=str(root))
    print(json.dumps({k: receipt[k] for k in receipt if k not in {"command"}}, indent=2)); return result.returncode


def template_audit(args):
    from rsi_kernel_agent.loop.templates import audit_template_queue
    result = audit_template_queue(args.reports)
    write_json(args.out, result)
    print(json.dumps(result["counts"], indent=2))
    return 0


def report(args):
    root = Path(args.root); stages = [load_json(path) for path in sorted(root.glob("S*/progress.json"))]
    receipts = [load_json(path) for path in root.rglob("receipt.json")]
    result = {"root": str(root), "stages": stages, "receipts": receipts,
              "next_commands": ["python tools/rsi_loop.py resume --receipt <receipt> --backend live"] if any(r.get("status") == "submitted" for r in receipts) else ["python tools/rsi_loop.py verify-plan --plan <manifest> --require-ready"]}
    write_json(root / "report.json", result); print(json.dumps(result, ensure_ascii=False, indent=2)); return 0


def resume(args):
    receipt = load_json(args.receipt)
    if receipt.get("backend") == "fixture":
        receipt.update({"resumed": True, "status": "not_run", "decision": "inconclusive",
                        "reason": "fixture_receipt_cannot_become_device_evidence"})
        write_json(args.receipt, receipt); print(json.dumps(receipt, indent=2)); return 0
    runtime = load_json(args.runtime) if args.runtime else {}
    state = Path(runtime.get("state", receipt.get("state", "")))
    client = Path(runtime.get("client", ""))
    if not state.is_dir() or not client.is_file():
        print(json.dumps({"status": "blocked", "reason": "original Method1 state and client required", "receipt": str(args.receipt)}, indent=2)); return 3
    try:
        from tools.tpu_method1 import Method1, reconcile
        api = Method1(client)
        if (state / "intent.json").exists() and not (state / "submission.json").exists():
            result = reconcile(state, api)
        elif (state / "submission.json").exists():
            result = load_json(state / "submission.json")
            detail = api.status(result); result = {**result, "remote_status": detail.get("status"), "resumed": True}
        else:
            result = {"status": "blocked", "reason": "no pending or submitted Method1 state"}
    except Exception as exc:
        result = {"status": "blocked", "reason": type(exc).__name__}
    print(json.dumps(result, indent=2)); return 0 if result.get("status") not in {"blocked"} else 3


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inventory"); p.add_argument("--root", type=Path); p.add_argument("--out", type=Path, required=True); p.set_defaults(func=cmd_inventory)
    p = sub.add_parser("replay"); p.add_argument("--root", type=Path); p.add_argument("--out", type=Path); p.add_argument("--suite", default="history"); p.add_argument("--actual-if-present", action="store_true"); p.add_argument("--require-archives", action="store_true"); p.add_argument("--mode", default="shadow"); p.set_defaults(func=cmd_replay)
    p = sub.add_parser("plan"); p.add_argument("--reports", type=Path, nargs="+"); p.add_argument("--profile", default="flex-full"); p.add_argument("--include-mla-decode", action="store_true", default=True); p.add_argument("--runtime", type=Path); p.add_argument("--out", type=Path, required=True); p.set_defaults(func=make_plan)
    p = sub.add_parser("verify-plan"); p.add_argument("--plan", type=Path, required=True); p.add_argument("--runtime", type=Path); p.add_argument("--require-ready", action="store_true"); p.set_defaults(func=verify_plan)
    p = sub.add_parser("execute"); p.add_argument("--plan", type=Path, required=True); p.add_argument("--runtime", type=Path); p.add_argument("--backend", choices=("fixture", "live"), default="fixture"); p.add_argument("--wait", action="store_true"); p.add_argument("--out", type=Path); p.set_defaults(func=execute)
    p = sub.add_parser("resume"); p.add_argument("--receipt", type=Path, required=True); p.add_argument("--runtime", type=Path); p.add_argument("--backend", choices=("fixture", "live"), default="fixture"); p.set_defaults(func=resume)
    p = sub.add_parser("template-audit"); p.add_argument("--reports", type=Path, nargs="+", required=True); p.add_argument("--out", type=Path, required=True); p.set_defaults(func=template_audit)
    p = sub.add_parser("report"); p.add_argument("--root", type=Path, required=True); p.set_defaults(func=report)
    args = parser.parse_args(argv); return args.func(args)

if __name__ == "__main__": raise SystemExit(main())
