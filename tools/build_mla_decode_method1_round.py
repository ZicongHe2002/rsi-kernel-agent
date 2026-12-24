from __future__ import annotations
import copy
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path("/mnt/d/rsi-kernel-agent")
BASE = Path("/home/fengluo/.cache/rsi-campaign-20261214/round-10/source/payload")
OUT = ROOT / ".artifacts/rsi-loop/20261221-v2/S1/implementation/mla-decode-method1-v3"
PAY = OUT / "source/payload"
CAND_ROOT = ROOT / ".artifacts/rsi-loop/20261221-v2/S1/implementation/sources/mla-decode-tree-v3"
ROUND_ID = "round-16"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.is_symlink()
    }


def copytree(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, symlinks=False)


def main() -> None:
    if OUT.exists():
        raise RuntimeError(f"round exists: {OUT}")
    PAY.mkdir(parents=True)
    (PAY / "tooling").mkdir()
    for name in ("input_archive.py", "tpu_round_runner.py", "main-requirements.in", "main-requirements.lock"):
        shutil.copy2(BASE / name, PAY / name)
    shutil.copy2(BASE / "tooling/uv", PAY / "tooling/uv")
    (PAY / "tooling/uv").chmod(0o755)
    shutil.copy2(ROOT / "tools/rsi_device/measure.py", PAY / "measure.py")
    shutil.copy2(ROOT / "tools/rsi_device/run_batch.py", PAY / "run_batch.py")
    copytree(BASE / "fixtures/mla_decode", PAY / "fixtures/mla_decode")
    copytree(BASE / "sources/main", PAY / "sources/main")
    copytree(CAND_ROOT, PAY / "sources/mla-decode-tree-v3")

    fixture = json.loads((PAY / "fixtures/mla_decode/fixture.json").read_text())
    parent = copy.deepcopy(fixture["candidate"])
    parent.update({
        "id": "mla-decode-contiguous-baseline-r16",
        "baseline": True,
        "method_label": "Frozen round-10 contiguous MLA Decode parent",
        "parent_candidate_id": None,
        "source_root": "sources/main",
        "source_commit": "round-10-main-frozen",
    })
    parent["source_files"] = hashes(PAY / "sources/main")
    parent["config"]["name"] = "mla_decode_baseline_r16"
    parent["config_sha256"] = hashlib.sha256(json.dumps(parent["config"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()

    candidate_config = copy.deepcopy(fixture["candidate"]["config"])
    candidate_config["name"] = "mla_decode_tree_v3_r16"
    candidate_config["tiling"]["block_size"] = 4096
    candidate = copy.deepcopy(parent)
    candidate.update({
        "id": "mla-decode-tree-v3-r16",
        "baseline": False,
        "method_label": "Static four-block balanced softmax tree without scatter",
        "parent_candidate_id": parent["id"],
        "source_root": "sources/mla-decode-tree-v3",
        "source_commit": "rsi-synthesis-mla-decode-tree-v3",
        "config": candidate_config,
    })
    candidate["config_sha256"] = hashlib.sha256(json.dumps(candidate_config, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    candidate["source_files"] = hashes(PAY / "sources/mla-decode-tree-v3")

    arms = [
        {"name": parent["id"], "family": "mla_decode", "scope": "public_call", "locator": "mla_decode"},
        {"name": candidate["id"], "family": "mla_decode", "scope": "public_call", "locator": "mla_decode"},
    ]
    windows = []
    for arm, direction in (
        (parent["id"], "forward"),
        (candidate["id"], "forward"),
        (parent["id"], "reverse"),
        (candidate["id"], "reverse"),
    ):
        windows.append({
            "id": f"mla_decode:decode:{arm}:{direction}",
            "family": "mla_decode",
            "layout": "decode",
            "arm": arm,
            "direction": direction,
            "scope": "public_call",
            "locator": "mla_decode",
            "events": 20,
        })
    manifest = {
        "schema_version": "rsi.decode.manifest.v1",
        "arms": arms,
        "windows": windows,
        "selected_layouts": [],
        "budget": {"total_events": 80, "events_per_window": 20, "device_windows": 4},
        "source_identity": {
            "parent_source_sha256": sha(PAY / "sources/main/pallas_kernels/kernels/mla_decode.py"),
            "candidate_source_sha256": sha(PAY / "sources/mla-decode-tree-v3/pallas_kernels/kernels/mla_decode.py"),
            "input_fixture_sha256": sha(PAY / "fixtures/mla_decode/fixture.json"),
        },
        "screen": {"min_devices": 1, "max_failed_windows": 0, "comparison": "candidate_vs_parent"},
    }
    descriptor = {
        "schema_version": "rsi.paired.v1",
        "round_id": ROUND_ID,
        "manifest": manifest,
        "execution_sequence": [row["id"] for row in windows],
        "budget": manifest["budget"],
        "scope_locator": {"mla_decode": {"scope": "public_call", "locator": "mla_decode"}},
        "preflight": {"root": "preflight", "reports": {arm["name"]: f"{arm['name']}/report.json" for arm in arms}, "required_status": "passed"},
        "flex": {},
        "decode": {parent["id"]: parent, candidate["id"]: candidate},
        "prior_job_ids": [1623, 1642, 1644, 1658],
    }
    (PAY / "round.json").write_text(json.dumps(descriptor, indent=2, sort_keys=True) + "\n")
    manifest_files = hashes(PAY)
    (PAY / "payload-manifest.json").write_text(json.dumps(dict(sorted(manifest_files.items())), indent=2, sort_keys=True) + "\n")
    shutil.copy2(ROOT / "tools/tpu_method1_launcher.py", OUT / "source/launch_round.py")
    print(json.dumps({
        "root": str(OUT),
        "round_id": ROUND_ID,
        "parent": parent["id"],
        "candidate": candidate["id"],
        "payload_files": len(manifest_files),
        "round_sha256": sha(PAY / "round.json"),
        "fixture_sha256": sha(PAY / "fixtures/mla_decode/fixture.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
