"""Independent evaluator CLI for S4 and S5.

Fixture mode exercises budgets and scores synthetic tables in a child process. It never creates a
promotion receipt and never turns synthetic data into live evidence.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp"); tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + chr(10), encoding="utf-8"); tmp.replace(path)

def _out(args, default): return Path(args.out) if args.out else ROOT / ".artifacts" / "rsi-loop" / default

def plan(args):
    from rsi_kernel_agent.evaluation.pilot import PilotConfig, expand_pilot, expand_selection
    config = PilotConfig.from_dict(load(args.config))
    manifest = (expand_selection if args.suite == "selection" else expand_pilot)(config)
    manifest.update({"ready": args.backend == "fixture", "backend": args.backend,
                     "evidence_kind": "synthetic" if args.backend == "fixture" else "live",
                     "execution_status": "not_run", "created_utc": datetime.now(timezone.utc).isoformat(),
                     "suite": args.suite})
    out = _out(args, "s5-plan"); out.mkdir(parents=True, exist_ok=True); write(out / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2)); return 0

def dry_run(args): return plan(args)

def diagnose(args):
    from rsi_kernel_agent.loop.diagnosis import run_diagnosis
    record = run_diagnosis(args.projection, args.round, args.effects, args.out, args.cutoff)
    print(json.dumps({k: v for k, v in record.items() if k not in ("facts", "result")}, indent=2))
    return 0


def selection_protocol():
    from rsi_kernel_agent.evaluation.pilot import PilotConfig, expand_selection
    return expand_selection(PilotConfig.from_dict(load(ROOT / "configs/rsi_loop/pilot.json")))


def epoch(args):
    import time
    from rsi_kernel_agent.evaluation.sealed import apply_selection, load_authorized_registry, selection_request
    from rsi_kernel_agent.loop.policy import PolicyRegistry
    out = _out(args, "s4")
    if args.backend == "fixture":
        registry = PolicyRegistry(initial_id=args.parent, initial_policy={"mode": "legacy"})
        result = registry.epoch([{"id": "fixture-error-1", "kind": "prediction_error", "refs": ["fixture"]}], expected_metric="covered_pairs")
        record = dict(registry=registry.snapshot(), result=result, backend="fixture", evidence_kind="synthetic")
    else:
        result = dict(status="blocked", decision="retain", reason="existing_selection_trial_required")
        if args.registry and args.trial and args.suite == "selection":
            try:
                protocol = selection_protocol()
                if args.runtime:
                    registry, decision = load_authorized_registry(args.registry, protocol, args.runtime)
                    result = apply_selection(args.registry, registry, protocol, decision, parent=args.parent,
                                             trial=args.trial, now=int(time.time()))
                else:
                    registry = PolicyRegistry.load(args.registry)
                    if registry.current()["id"] != args.parent or registry.versions[args.trial]["status"] != "trial":
                        raise ValueError("stale policy pair")
                    request = selection_request(protocol, registry, parent=args.parent, trial=args.trial)
                    write(out / "selection-request.json", request)
                    result["reason"] = "independent_evaluator_binding_required"
            except (ValueError, TypeError, AttributeError, OSError, KeyError, OverflowError):
                result = dict(status="blocked", decision="retain", reason="selection_binding_rejected")
        record = dict(result=result, backend="live", evidence_kind="unknown" if result["status"] == "blocked" else "live")
    write(out / "epoch.json", record)
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") in {"trial", "retain", "promoted"} else 3


def evaluate(args):
    from rsi_kernel_agent.evaluation.pilot import PilotConfig, expand_pilot, expand_selection
    from rsi_kernel_agent.evaluation.runner import evaluate_fixture
    from rsi_kernel_agent.evaluation.rehearsal import make_table
    from rsi_kernel_agent.evaluation.sealed import read_aggregate
    result = dict(decision="retain",status="blocked",reason="frozen_evaluation_plan_required")
    if args.plan and args.plan.is_file():
        try:
            item=load(args.plan)
            config=PilotConfig.from_dict(load(ROOT / "configs/rsi_loop/pilot.json"))
            manifest=(expand_selection if item["profile"]=="selection" else expand_pilot)(config)
            if (any(item.get(k)!=v for k,v in manifest.items()) or item["backend"]!=args.backend
                    or item["suite"]!=manifest["profile"]):
                raise ValueError("frozen evaluation plan mismatch")
            if args.backend=="fixture":
                result=evaluate_fixture(manifest,make_table(manifest))
                result["protocol_digest"]=manifest["protocol_digest"]
            elif not args.runtime:
                result["reason"]="independent_evaluator_binding_required"
            else:
                result=read_aggregate(args.runtime,manifest,registry_path=args.registry,selection_plan=selection_protocol())
        except (OSError, KeyError, TypeError, ValueError, AttributeError, RuntimeError):
            result=dict(decision="retain",status="blocked",reason="plan_or_evaluator_binding_rejected")
    result["backend"]=args.backend
    write(_out(args,"s5") / "evaluation.json",result)
    print(json.dumps(result,indent=2))
    return 0 if result["status"]=="scored" else 3


def rollback(args):
    from rsi_kernel_agent.loop.policy import PolicyRegistry
    try:
        if args.runtime:
            from rsi_kernel_agent.evaluation.sealed import load_authorized_registry
            registry, _ = load_authorized_registry(args.registry, selection_protocol(), args.runtime)
        else:
            registry = PolicyRegistry.load(args.registry)
        result = registry.rollback(args.to)
        if result["status"] == "rolled_back":
            registry.save(args.registry)
    except (OSError, TypeError, KeyError, ValueError, AttributeError) as exc:
        result = {"status": "blocked", "reason": str(exc)}
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "rolled_back" else 3

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    for name, func in [("plan", plan), ("dry-run", dry_run)]:
        p = sub.add_parser(name); p.add_argument("--config", default=str(ROOT / "configs/rsi_loop/pilot.json")); p.add_argument("--out"); p.add_argument("--backend", default="fixture", choices=("fixture","live")); p.add_argument("--suite", default="pilot-3arm", choices=("pilot-3arm", "selection")); p.set_defaults(func=func)
    p = sub.add_parser("diagnose")
    for key in ("projection", "round", "effects", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--cutoff", type=int, required=True)
    p.set_defaults(func=diagnose)
    p = sub.add_parser("epoch"); p.add_argument("--registry", type=Path); p.add_argument("--trial"); p.add_argument("--parent", default="R0"); p.add_argument("--suite", default="selection"); p.add_argument("--runtime"); p.add_argument("--backend", default="fixture", choices=("fixture","live")); p.add_argument("--out"); p.set_defaults(func=epoch)
    p = sub.add_parser("evaluate"); p.add_argument("--plan", type=Path); p.add_argument("--runtime"); p.add_argument("--registry", type=Path); p.add_argument("--backend", default="fixture", choices=("fixture","live")); p.add_argument("--out"); p.set_defaults(func=evaluate)
    p = sub.add_parser("rollback"); p.add_argument("--runtime"); p.add_argument("--to", default="R0"); p.add_argument("--registry", type=Path, default=ROOT / ".artifacts/rsi-loop/s4/registry.json"); p.set_defaults(func=rollback)
    args = parser.parse_args(argv); return args.func(args)
if __name__ == "__main__": raise SystemExit(main())
