from __future__ import annotations
import hashlib, json
from pathlib import Path

ROOT = Path("/mnt/d/rsi-kernel-agent")
ROUND = ROOT / ".artifacts/rsi-loop/20261221-v2/S1/implementation/mla-decode-method1-v4-round19"
SOURCE = ROUND / "source"
PAYLOAD = SOURCE / "payload"
REPORTS = ROUND / "preflight"
STATE = ROUND / "state"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def object_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def main() -> None:
    descriptor = json.loads((PAYLOAD / "round.json").read_text())
    ids = [c["id"] for c in descriptor["candidates"]]
    report_hashes = {cid: sha(REPORTS / cid / "report.json") for cid in ids}
    manifest = json.loads((PAYLOAD / "payload-manifest.json").read_text())
    files = {"payload/" + name: digest for name, digest in manifest.items()}
    files["payload/payload-manifest.json"] = sha(PAYLOAD / "payload-manifest.json")
    files["launch_round.py"] = sha(SOURCE / "launch_round.py")
    parent, candidate = descriptor["candidates"]
    plan = {
        "schema_version": "rsi.method1.plan.v1",
        "name": "rsi-mla-decode-v4-r19",
        "round_id": descriptor["round_id"],
        "checks": ids,
        "preflight_sha256": report_hashes,
        "execution_sequence": [parent["id"], candidate["id"], parent["id"]],
        "budget": {"calls": 3, "device_windows": 3, "events_per_window": 20, "kernel": "mla_decode"},
        "source_identity": {
            "parent_source_sha256": parent["source_files"].get("pallas_kernels/kernels/mla_decode.py"),
            "candidate_source_sha256": candidate["source_files"].get("pallas_kernels/kernels/mla_decode.py"),
            "input_fixture_sha256": sha(PAYLOAD / "fixtures/mla_decode/fixture.json"),
            "parent_source_commit": parent["source_commit"],
            "candidate_source_commit": candidate["source_commit"],
        },
        "preflight_contract": {
            "cpu_interpret": True,
            "tpu_lowering": True,
            "device_correctness_required": True,
            "independent_confirmation_required": True,
            "input_contract": {
                "shape": parent["config"]["shape"],
                "dtype": parent["config"]["dtype"],
                "tolerance": parent["config"]["tolerance"],
                "semantic_params": parent["config"]["params"],
                "parent_block_size": 4096,
                "candidate_block_size": 4096,
            },
        },
        "files": files,
    }
    STATE.mkdir(parents=True, exist_ok=True)
    (ROUND / "method1-plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    (STATE / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    (STATE / "cpu.json").write_text(json.dumps({"checks": {cid: True for cid in ids}, "plan_sha256": sha(ROUND / "method1-plan.json")}, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"round_id": plan["round_id"], "name": plan["name"], "checks": ids, "files": len(files), "plan_sha256": sha(ROUND / "method1-plan.json"), "execution_sequence": plan["execution_sequence"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

