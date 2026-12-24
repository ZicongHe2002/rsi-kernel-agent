"""Build a hash-checked paired source tree and its Method1 seal input."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from variants import grouped_flex, decode_probe

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]
from tpu_method1 import object_sha, read, require, sha, write
from rsi_kernel_agent.loop.flex import build_flex_plan
from rsi_kernel_agent.loop.synthesis import ImplementationSpec, synthesize_from_provider


def copy_verified(src, dest, identity):
    require(not src.is_symlink() and src.is_file() and sha(src) == identity,
            f"Changed input {src.name}")
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        shutil.copyfile(src, dest)
    require(sha(dest) == identity, f"Unexpected existing {dest.name}")


def rebuild_payload_manifest(payload):
    manifest_path = payload / "payload-manifest.json"
    actual = {}
    for path in payload.rglob("*"):
        if path.is_file() and path != manifest_path:
            require(not path.is_symlink(), f"Symlink in payload: {path}")
            actual[path.relative_to(payload).as_posix()] = sha(path)
    write(manifest_path, dict(sorted(actual.items())))
    return actual


def build_method1_plan(root, source, loop_plan, round_descriptor, reports=None):
    payload = source / "payload"
    manifest = read(payload / "payload-manifest.json")
    files = {"payload/" + name: digest for name, digest in manifest.items()}
    files["payload/payload-manifest.json"] = sha(payload / "payload-manifest.json")
    files["launch_round.py"] = sha(source / "launch_round.py")
    arms = [arm["name"] for arm in loop_plan["arms"]]
    preflight = {}
    preflight_rounds = set()
    if reports is not None:
        for arm in arms:
            report = reports / arm / "report.json"
            require(report.is_file(), f"Missing preflight report: {arm}")
            preflight[arm] = sha(report)
            preflight_rounds.add(read(report).get("round_sha256"))
        require(len(preflight_rounds) == 1 and None not in preflight_rounds,
                "Preflight reports do not share one descriptor identity")
    method1 = {
        "schema_version": "rsi.method1.plan.v1",
        "name": "rsi-flex-mla-20261221-v2",
        "round_id": round_descriptor["round_id"],
        "checks": arms,
        "preflight_sha256": preflight,
        "execution_sequence": round_descriptor["execution_sequence"],
        "budget": loop_plan["budget"],
        "source_identity": loop_plan["source_identity"],
        "loop_manifest_sha256": object_sha(loop_plan),
        "round_descriptor_sha256": sha(payload / "round.json"),
        "scope_locator": {
            "flex": {"scope": "main_kernel", "locator": "flex_attention_fwd"},
            "mla_decode": {"scope": "public_call", "locator": "mla_decode"},
        },
        "preflight_contract": {
            "root": "preflight",
            "reports": {arm: f"{arm}/report.json" for arm in arms},
            "status": "passed",
            "independent": False,
            "descriptor_reuse": reports is not None and bool(preflight_rounds) and
                                next(iter(preflight_rounds), None) != sha(payload / "round.json"),
        },
        "preflight_round_sha256": next(iter(preflight_rounds), None),
        "files": files,
    }
    write(root / "method1-plan.json", method1)
    return method1


def prepare(root, flex, r10, profile, reports=None):
    root.mkdir(exist_ok=True, parents=True)
    require(not (root / "state/plan.json").exists(), "Use the sealed state for recovery")
    source = root / "source"
    payload = source / "payload"
    plan = build_flex_plan(profile=profile, include_mla_decode=True)
    old = read(ROOT / ".artifacts/flex-packed16-e74c691/plan.json")["files"]
    base = read(ROOT / ".artifacts/tpu-campaign-20261214/round-10/plan.json")["files"]
    for path, identity in old.items():
        if path.startswith(("payload/src/", "payload/tooling/", "payload/fixtures/")) or path in (
                "payload/fixture.json", "payload/requirements.lock"):
            if path.endswith("/smoke.py"):
                continue
            copy_verified(flex / path, source / path, identity)
    src = payload / "src"
    (src / "factorial.py").write_text(grouped_flex((src / "flex_f16.py").read_bytes()))
    common = (src / "common_flex.py").read_text()
    (src / "grouped.py").write_text(common.replace(
        "compute_heads=a['group'])", "compute_heads=a['group'],**a.get('static_flags', {}))"))
    require(sha(flex / "payload/experiment.json") == old["payload/experiment.json"],
            "Bad Flex descriptor")
    anchors = read(flex / "payload/experiment.json")["arms"]
    flex_arms = {}
    for arm in plan["arms"]:
        name = arm["name"]
        if arm["family"] != "flex_packed":
            continue
        config = dict(anchors["F16" if name == "Q" else "M512"])
        if name not in ("P", "Q"):
            config.update(module="factorial", kernel_sha256=sha(src / "factorial.py"),
                          static_flags=arm["static_flags"])
        flex_arms[name] = config
    require(sha(r10 / "round.json") == base["payload/round.json"], "Bad R10 descriptor")
    candidates = [c for c in read(r10 / "round.json")["candidates"] if c["kernel"] == "mla_decode"]
    decode = {"MLA-0": candidates[0], "MLA-P": candidates[2]}
    require(decode["MLA-P"]["id"] == "r10-mla-decode-fold-b", "Parent identity")
    for path, identity in base.items():
        rel = path.removeprefix("payload/")
        if rel.startswith(("fixtures/mla_decode/", "sources/main/", "sources/r10-mla-decode-fold-b/")) or rel in (
                "input_archive.py", "tpu_round_runner.py", "main-requirements.lock"):
            copy_verified(r10 / rel, payload / rel, identity)
    filename = "pallas_kernels/kernels/mla_decode.py"
    parent = payload / decode["MLA-P"]["source_root"] / filename
    implementation = ImplementationSpec(
        "fold-base2", "agent_composition", "exp(x)=2**(x*log2(e))",
        ["fp32 row max", "valid predicate", "masked scores excluded"], [filename], ["body"],
        ["q", "new_kv", "cache", "lengths"], ["O", "updated_cache"],
        ["rounding", "exp2 lowering"], {"extra_cache_bytes": 0},
        {"expected": "base-2 exponential"}, ["cpu", "lower", "full_cache", "tpu"], sha(parent))
    code, patch = decode_probe(parent.read_text())
    trial = synthesize_from_provider(implementation, lambda spec, feedback: patch, max_attempts=1)
    require(trial["status"] == "generated", "Rejected probe")
    write(root / "proposal.json", trial)
    decoded = dict(decode["MLA-P"], source_root="sources/exp2-probe", id="decode-exp2-fold")
    for name, identity in decoded["source_files"].items():
        dest = payload / decoded["source_root"] / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        if name == filename:
            dest.write_text(code)
        else:
            copy_verified(parent.parents[2] / name, dest, identity)
    decoded["source_files"] = {**decoded["source_files"], filename: sha(payload / decoded["source_root"] / filename)}
    decode["MLA-X"] = decoded
    shutil.copyfile(ROOT / "tools/tpu_method1_launcher.py", source / "launch_round.py")
    shutil.copyfile(ROOT / "tools/rsi_device/measure.py", payload / "measure.py")
    shutil.copyfile(ROOT / "tools/rsi_device/run_batch.py", payload / "run_batch.py")
    round_descriptor = {
        "schema_version": "rsi.paired.v1",
        "round_id": "round-11",
        "manifest": plan,
        "execution_sequence": [row["id"] for row in plan["windows"]],
        "budget": plan["budget"],
        "scope_locator": {
            "flex": {"scope": "main_kernel", "locator": "flex_attention_fwd"},
            "mla_decode": {"scope": "public_call", "locator": "mla_decode"},
        },
        "preflight": {
            "root": "preflight",
            "reports": {arm["name"]: f"{arm['name']}/report.json" for arm in plan["arms"]},
            "required_status": "passed",
        },
        "flex": flex_arms,
        "decode": decode,
        "prior_job_ids": [1451, 1419],
    }
    write(payload / "round.json", round_descriptor)
    payload_manifest = rebuild_payload_manifest(payload)
    write(root / "manifest.json", plan)
    if reports is not None:
        build_method1_plan(root, source, plan, round_descriptor, reports)
    else:
        print("Round descriptor prepared. Run CPU preflight, then rebuild method1-plan.json with reports.")
    print("Prepared", root, "payload_files", len(payload_manifest), "events", plan["budget"]["total_events"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ("root", "flex", "r10"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--profile", default="flex-full")
    ap.add_argument("--reports", type=Path)
    args = ap.parse_args()
    prepare(**vars(args))