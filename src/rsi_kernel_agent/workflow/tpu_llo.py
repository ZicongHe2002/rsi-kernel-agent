"""Import the four scheduled compiler passes for every measured Method1 invocation."""

import json
import re
import tempfile
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from ..contracts import ArtifactRef
from .diagnostics import import_compile_attempt, read_compile_attempt
from .tpu_history import check

UNITS = {
    "gqa_fwd": {"gqa_fwd"},
    "mla_fwd": {"mla_fwd_single_call"},
    "mla_decode": {"mla_decode_contiguous_attention", "mla_decode_contiguous_prepare"},
}
PASSES = {
    "post-delay-converter",
    "final_hlo-static-per-bundle-utilization",
    "schedule-analysis_final_bundles",
    "final_bundles",
}


def files_for(names, row):
    prefix = "runs/" + row["original_run"] + "/dump_jf/"
    pattern = re.compile(re.escape(prefix) + r"([0-9]+-([a-z0-9_]+)\.[0-9]+)-[0-9]+-(.+)\.txt")
    groups = {}
    for name in names:
        m = pattern.fullmatch(name)
        if m and m[2] in UNITS[row["kernel"]] and m[3] in PASSES:
            group = groups.setdefault(m[2], {})
            check(m[3] not in group, "Repeated compiler pass")
            group[m[3]] = (m[1], name)
    check(
        set(groups) == UNITS[row["kernel"]]
        and all(set(g) == PASSES and len({i for i, _ in g.values()}) == 1 for g in groups.values()),
        "Missing or mixed LLO groups",
    )
    return sorted(name for g in groups.values() for _, name in g.values())


def context(store, row, flags):
    eid = store.get(row["evaluation_id"]).evidence_ids[0]
    raw = store.get(eid).artifacts[0]
    env = json.loads(store.artifacts.read(raw))["environment"]
    ctx = {
        "mode": "runtime_dump",
        "compiler": {"jax": None, "jaxlib": None, "libtpu": None, "xla_build": None},
        "target": {"backend": "google_tpu", "device_kind": None, "topology": None, "mesh": None},
        "flags": {
            "XLA_FLAGS": None,
            "LIBTPU_INIT_ARGS": None,
            "codegen_flags": None,
            "JAX_ENABLE_X64": None,
            "JAX_DEFAULT_MATMUL_PRECISION": None,
        },
        "basis": {},
    }
    for group, key, path in [
        ("compiler", "jax", ["jax"]),
        ("compiler", "jaxlib", ["jaxlib"]),
        ("compiler", "libtpu", ["packages", "libtpu"]),
        ("target", "device_kind", ["devices", 0, "device_kind"]),
    ]:
        actual = env
        for p in path:
            actual = actual[p]
        ctx[group][key] = actual
        ctx["basis"][group + "." + key] = {"artifact_ref": asdict(raw), "path": ["environment", *path]}
    ref = asdict(store.artifacts.put(flags))
    for k in ["XLA_FLAGS", "LIBTPU_INIT_ARGS"]:
        ctx["flags"][k] = json.loads(flags)[k]["effective"]
        ctx["basis"]["flags." + k] = {"artifact_ref": ref, "path": [k, "effective"]}
    return ctx


def import_passes(store, path, rows, report, publish):
    with ZipFile(path) as z:
        names = z.namelist()
        check(len(names) == len(set(names)), "Duplicate entries")
        raw = z.read("download-manifest.json")
        check(sha256(raw).hexdigest() == report["download_manifest_sha256"], "Untrusted dump inventory")
        manifest = json.loads(raw)

        def checked(name):
            m = manifest[name]
            check(z.getinfo(name).file_size == m["size_bytes"] <= 64 << 20, "Bad compiler file length")
            data = z.read(name)
            check(sha256(data).hexdigest() == m["sha256"], "Corrupt compiler file")
            return data

        for row in rows:
            run = row["original_run"]
            files = files_for(names, row)
            check(
                row["job"] == str(report["job_id"]) and files == files_for(manifest, row),
                "Wrong job or partial files",
            )
            flags = checked("runs/" + run + "/compiler_environment.json")
            with tempfile.TemporaryDirectory() as tmp:
                for name in files:
                    (Path(tmp) / Path(name).name).write_bytes(checked(name))
                spec = {
                    "schema_version": 1,
                    "binding": row["binding"],
                    "compile_context": context(store, row, flags),
                    "hardware_profile": None,
                }
                attempt = import_compile_attempt(
                    store, spec, Path(tmp), key="measured-" + row["binding"]["run_id"]
                )
            saved = read_compile_attempt(store, attempt.id)
            check(
                saved["analysis"]["status"] == "parsed" and not saved["runtime_link"]["mismatches"],
                "LLO parse or context mismatch",
            )
            summary = json.loads(store.artifacts.read(ArtifactRef(**saved["analysis"]["summary_ref"])))
            check(
                {u["locator"]["name"].rsplit(".", 1)[0] for u in summary["units"]} == UNITS[row["kernel"]],
                "Missing analysis",
            )
            publish(run, saved, summary)
            row["compile_attempt_id"] = attempt.id


def compiler_signals(store, rows, decision):
    by_run = {r["original_run"]: r for r in rows}
    if not any(r.get("compile_attempt_id") for r in rows):
        return
    for call in decision["calls"]:
        r = by_run[call["run"]]
        attempt_id = r["compile_attempt_id"]
        saved = read_compile_attempt(store, attempt_id)
        check(
            saved["binding"] == r["binding"] and saved["analysis"]["status"] == "parsed",
            "Wrong LLO binding",
        )
        report = json.loads(store.artifacts.read(ArtifactRef(**saved["analysis"]["summary_ref"])))
        call["llo"] = {
            u["locator"]["name"].rsplit(".", 1)[0]: {
                k: m["value"] for k, m in u["metrics"].items() if m["value"] is not None
            }
            for u in report["units"]
        }
        call["compile_attempt_id"] = attempt_id
    decision["static_comparisons"] = listing_deltas(decision)
    decision.update(
        level="scheduled_public_hlo_and_static_llo", llo_analyzed=True, runtime_link="unverified"
    )


def listing_deltas(decision):
    """Withhold deltas on repeat drift. A singleton (n=1) is descriptive only."""
    by_id = {r["run"]: r for r in decision["calls"]}
    control = next(a for a in decision["arms"] if a["first"] == decision["parent_run"])
    units = by_id[control["first"]]["llo"]
    out = []
    for a in decision["arms"]:
        if a is control:
            continue
        alt = by_id[a["first"]]["llo"]
        check(alt.keys() == units.keys(), "Static units differ")
        stable = all(by_id[r]["llo"] == by_id[x["first"]]["llo"] for x in (control, a) for r in x["runs"])
        delta = {}
        if stable:
            for name, base in units.items():
                delta[name] = {k: alt[name][k] - base[k] for k in base if k in alt[name]}
        out.append(
            {
                "run": a["first"],
                "n": a["n"],
                "consistent": stable,
                "listing_delta": delta,
                "latency_change_pct": 100 * (a["mean_us"] / control["mean_us"] - 1),
            }
        )
    return out
