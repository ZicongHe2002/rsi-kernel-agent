from __future__ import annotations
import hashlib
import json
from pathlib import Path

ROOT = Path("/mnt/d/rsi-kernel-agent")
ROUND = ROOT / ".artifacts/rsi-loop/20261221-v2/S1/implementation/mla-decode-method1-v3"
SOURCE = ROUND / "source"
PAYLOAD = SOURCE / "payload"
REPORTS = ROUND / "preflight"
STATE = ROUND / "state"
PLAN = ROUND / "method1-plan.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def object_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def main() -> None:
    descriptor = json.loads((PAYLOAD / "round.json").read_text())
    manifest = descriptor["manifest"]
    arms = [arm["name"] for arm in manifest["arms"]]
    report_hashes = {arm: sha(REPORTS / arm / "report.json") for arm in arms}
    payload_manifest = json.loads((PAYLOAD / "payload-manifest.json").read_text())
    files = {"payload/" + name: digest for name, digest in payload_manifest.items()}
    files["payload/payload-manifest.json"] = sha(PAYLOAD / "payload-manifest.json")
    files["launch_round.py"] = sha(SOURCE / "launch_round.py")
    plan = {
        "schema_version": "rsi.method1.plan.v1",
        "name": "rsi-mla-decode-v3-r16",
        "round_id": descriptor["round_id"],
        "checks": arms,
        "preflight_sha256": report_hashes,
        "preflight_round_sha256": sha(PAYLOAD / "round.json"),
        "execution_sequence": descriptor["execution_sequence"],
        "budget": descriptor["budget"],
        "source_identity": manifest["source_identity"],
        "loop_manifest_sha256": object_sha(manifest),
        "round_descriptor_sha256": sha(PAYLOAD / "round.json"),
        "scope_locator": descriptor["scope_locator"],
        "preflight_contract": {
            "root": "preflight",
            "reports": {arm: f"{arm}/report.json" for arm in arms},
            "status": "passed",
            "independent": True,
            "input_contract": {
                "shape": descriptor["decode"][arms[0]]["config"]["shape"],
                "dtype": descriptor["decode"][arms[0]]["config"]["dtype"],
                "tolerance": descriptor["decode"][arms[0]]["config"]["tolerance"],
                "semantic_params": {k: v for k, v in descriptor["decode"][arms[0]]["config"]["params"].items() if k not in {"vmem_limit_bytes"}},
            },
        },
        "files": files,
    }
    STATE.mkdir(parents=True, exist_ok=True)
    PLAN.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"plan": str(PLAN), "round_id": plan["round_id"], "name": plan["name"], "checks": arms, "files": len(files), "plan_sha256": sha(PLAN)}, indent=2))


if __name__ == "__main__":
    main()
