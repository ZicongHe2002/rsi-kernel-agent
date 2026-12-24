"""Run the repository LLOscope adapter on round-10 v6e AOT pass groups."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

from tpu_method1 import read, require, write

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / ".artifacts/tpu-campaign-20261214/round-10"
A = D / "aot-lloscope"
OBJECTS = A / "objects"


def run():
    sys.path.insert(0, str(ROOT / "src"))
    from rsi_kernel_agent.artifacts import ArtifactRef, ArtifactStore
    from rsi_kernel_agent.profiler.lloscope_adapter import analyze_dump, snapshot_dump

    store = ArtifactStore(OBJECTS)
    summary = {}
    for c in read(D / "round.json")["candidates"]:
        cid = c["id"]
        folder = A / cid
        comp = read(folder / "compile.json")
        units = {}
        for name, info in comp["units"].items():
            with tempfile.TemporaryDirectory(dir=str(A)) as tmp:
                tmp = Path(tmp)
                for actual in info["passes"]:
                    shutil.copyfile(folder / actual, tmp / actual)
                inv = snapshot_dump(store, tmp)
                report = analyze_dump(store, inv)
                require(
                    report["analysis"]["status"] == "parsed",
                    f"{cid}/{name}: {report['analysis'].get('reason')}",
                )
                raw = json.loads(
                    store.read(ArtifactRef(**report["analysis"]["summary_ref"]))
                )
                units[name] = {
                    "role": info["role"],
                    "pass_count": len(info["passes"]),
                    "inventory_digest": inv["inventory_digest"],
                    "summary_sha256": sha256_json(raw),
                    "compiler_summary": summarize(raw),
                    "report": report,
                }
        summary[cid] = {
            "candidate": cid,
            "kernel": c["kernel"],
            "units": units,
            "compiler": comp["compiler"],
            "stablehlo_sha256": comp["compiler"]["stablehlo_sha256"],
            "optimized_sha256": comp["optimized_sha256"],
        }
        write(folder / "lloscope.json", summary[cid])
        print(
            "LLOscope",
            cid,
            {n: u["compiler_summary"] for n, u in units.items()},
            flush=True,
        )
    out = {
        "round": "round-10",
        "scope": "local_v6e_aot",
        "sdk": "0.3.4",
        "candidates": len(summary),
        "units": sum(len(v["units"]) for v in summary.values()),
        "passes": sum(
            u["pass_count"] for v in summary.values() for u in v["units"].values()
        ),
        "candidate_rows": summary,
        "objects": str(OBJECTS.relative_to(D)),
    }
    write(A / "summary.json", out)
    print("SUMMARY", out["candidates"], out["units"], out["passes"], flush=True)


def sha256_json(value):
    import hashlib

    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def summarize(raw):
    result = {}
    for u in raw.get("units", []):
        result[u["locator"]["name"]] = {
            k: v["value"]
            for k, v in u.get("metrics", {}).items()
            if v.get("value") is not None
        }
    return result


if __name__ == "__main__":
    run()
