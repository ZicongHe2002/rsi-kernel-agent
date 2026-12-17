"""Bind the newest saved Method1 context to its actual public HLO and raw windows."""

import base64
import json
import math
import re
from collections import defaultdict
from hashlib import file_digest, sha256
from statistics import mean
from zipfile import ZipFile

from ..contracts import EvaluationContext, canonical_json
from .tpu_history import check, validate_row
from .tpu_proposals import verified_trials


def latest_context(contexts, workload_id):
    matches = [c for c in contexts if c.workload_id == workload_id and "job_id" in c.protocol]
    check(matches, "No Method1 context for exact workload")
    return max(matches, key=lambda c: int(c.protocol["job_id"]))


def parse_hlo(text, expected):
    """Only trust scheduled HLO and the exact decoded Mosaic bodies in the qualified report."""
    check(text.startswith("HloModule ") and "is_scheduled=true" in text.splitlines()[0], "Unscheduled HLO")
    calls = []
    bodies = []
    sizes = []
    for line in text.splitlines():
        if " custom-call(" not in line:
            continue
        check(
            'custom_call_target="tpu_custom_call"' in line and "backend_config=" in line,
            "Unsupported custom call",
        )
        backend = json.loads(line.split("backend_config=", 1)[1])
        body = base64.b64decode(backend["custom_call_config"]["body"], validate=True)
        bodies.append(sha256(body).hexdigest())
        calls.append(line.split(" = ", 1)[0].split("%")[-1])
        scoped = [
            int(s["size"]) for s in backend.get("used_scoped_memory_configs", []) if s["memory_space"] == "1"
        ]
        check(all(v >= 0 for v in scoped), "Invalid static allocation")
        sizes.append(max(scoped, default=None))
    check(bodies and sorted(bodies) == sorted(expected), "Foreign Mosaic body")
    return {
        "calls": calls,
        "bodies": bodies,
        "per_call_bytes": sizes,
        "scoped_bytes": max(sizes) if None not in sizes else None,
        "copies": [int(i) for i in re.findall(r" copy\(%args_(\d+)_\.\d+\)", text)],
        "alias": bool(
            re.search(r"input_output_alias=\{\s*\{1\}: \(2,", text.splitlines()[0])
            and "output_to_operand_aliasing={{1}: (3, {})}" in text
        ),
    }


def compare(rows, minimum_pct=1.0):
    """One p50 per invocation. A screening threshold is a policy, never a significance test."""
    check(rows and len({r["run"] for r in rows}) == len(rows), "Missing or duplicate run")
    check(math.isfinite(minimum_pct) and minimum_pct >= 0, "Invalid screening threshold")
    groups = defaultdict(list)
    fixed = None
    for r in rows:
        check(type(r["us"]) in (float, int) and math.isfinite(r["us"]) and r["us"] > 0, "Invalid time")
        cfg = r["config"]
        shape = {k: v for k, v in cfg.items() if k != "tiling"}
        if fixed is None:
            fixed = shape
        check(fixed == shape, "Mixed fixed inputs")
        if not r["baseline"]:
            groups[r["source"], canonical_json(cfg)].append(r)
    arms = []
    for members in groups.values():
        first = members[0]
        h = first["hlo"]
        check(all(r["hlo"] == h for r in members), "Compiler drift within repeated arm")
        values = [r["us"] for r in members]
        arms.append(
            {
                "first": first["run"],
                "runs": [r["run"] for r in members],
                "n": len(values),
                "mean_us": mean(values),
                "range_us": [min(values), max(values)],
                "source": first["source"],
                "tiling": first["config"]["tiling"],
                "scoped_bytes": h["scoped_bytes"],
                "copies": h["copies"],
                "alias": h["alias"],
            }
        )
    repeats = [a for a in arms if a["n"] >= 2]
    check(repeats, "At least one replicated arm required")
    best = min(repeats, key=lambda a: a["mean_us"])
    parent = repeats[0]
    action = "retain_replicated_control"
    if len(repeats) > 1:
        runner = min((a for a in repeats if a is not best), key=lambda a: a["mean_us"])
        if (
            best["range_us"][1] >= min(a["range_us"][0] for a in repeats if a is not best)
            or 100 * (1 - best["mean_us"] / runner["mean_us"]) < minimum_pct
        ):
            action = "inconclusive_retest"
        else:
            parent = best
    if action != "inconclusive_retest" and any(
        a["n"] == 1 and a["mean_us"] < best["range_us"][0] for a in arms
    ):
        action = "replicate_singleton"
    reversals = []
    if fixed["kernel"] == "mla_decode":
        for a in repeats:
            for b in arms:
                x, y = [r["tiling"]["block_size"] for r in (a, b)]
                if (
                    y <= x
                    or a["source"] != b["source"]
                    or {**a["tiling"], "block_size": y} != b["tiling"]
                    or b["range_us"][0] <= a["range_us"][1]
                ):
                    continue
                steps = [math.ceil(fixed["shape"]["seq_len"] / v) for v in (x, y)]
                if steps[1] >= steps[0]:
                    continue
                reversals.append(
                    {
                        "runs": [a["first"], b["first"]],
                        "steps": steps,
                        "blocks": [x, y],
                        "scoped_bytes": [a["scoped_bytes"], b["scoped_bytes"]],
                        "slower_pct": 100 * (b["mean_us"] / a["mean_us"] - 1),
                        "repeat_required": b["n"] == 1,
                    }
                )
    return {
        "action": action,
        "parent_run": parent["first"],
        "arms": arms,
        "reversals": reversals,
        "minimum_pct": minimum_pct,
        "winner_confirmed": False,
    }


def load_audit(controller, rows, workload_id, path):
    """The immutable Store report is the trust root. No fallback to a previous job."""
    store = controller.store
    ctx = latest_context(
        [x for x in store.history(controller.task_id) if isinstance(x, EvaluationContext)], workload_id
    )
    rows = [r for r in rows if r["binding"]["context_id"] == ctx.id]
    verified_trials(controller, ctx.id, rows)
    check(rows, "Missing newest job")

    def evidence(r):
        return store.get(store.get(r["evaluation_id"]).evidence_ids[0])

    _, report_ref, spec_ref = evidence(rows[0]).artifacts
    report = json.loads(store.artifacts.read(report_ref))
    spec = json.loads(store.artifacts.read(spec_ref))
    check(
        str(report["job_id"]) == ctx.protocol["job_id"]
        and report["round_id"] == ctx.protocol["round_id"] == spec["round_id"]
        and report["job_status"] == "SUCCEEDED"
        and report["round_status"] == "completed"
        and report["payload_sha256"] == ctx.protocol["payload_sha256"]
        and report["round_sha256"] == spec_ref.digest,
        "Stale or failed job report",
    )
    with path.open("rb") as stream:
        check(file_digest(stream, "sha256").hexdigest() == report["audit_sha256"], "Stale audit ZIP")
    selected = {r["original_run"]: r for r in rows}
    calls = []
    flag_digest = None
    raw_paths = set()
    workload = store.get(workload_id)
    candidates = {c["id"]: c for c in spec["candidates"]}
    with ZipFile(path) as archive:
        check(len(archive.namelist()) == len(set(archive.namelist())), "Duplicate ZIP paths")
        raw = archive.read("download-manifest.json")
        check(sha256(raw).hexdigest() == report["download_manifest_sha256"], "Invalid audit inventory")
        files = json.loads(raw)

        def read(name):
            meta = files[name]
            check(
                archive.getinfo(name).file_size == meta["size_bytes"] <= 64 * 1024**2, "Unexpected file size"
            )
            data = archive.read(name)
            check(sha256(data).hexdigest() == meta["sha256"], "Member digest mismatch")
            return data

        check(
            json.loads(read("input-archive.json"))["payload_manifest_sha256"] == report["payload_sha256"],
            "Wrong payload",
        )
        for rr in report["rows"]:
            rid = rr["run_id"]
            if rid not in selected:
                continue
            r = selected[rid]
            b = r["binding"]
            ev = evidence(r)
            prefix = "runs/" + rid + "/"
            candidate = candidates[r["original_id"]]
            cfg = candidate["config"]
            kernel = cfg["kernel"]
            check(
                ev.artifacts[1:] == (report_ref, spec_ref)
                and json.loads(store.artifacts.read(ev.artifacts[0])) == rr
                and validate_row(rr, candidate) == r["ms"]
                and candidate == json.loads(read(prefix + "candidate.json"))
                and r["kernel"] == kernel == rr["kernel"]
                and rr["environment"] == ctx.environment == json.loads(read(prefix + "environment.json"))
                and candidate["config_sha256"]
                == b["config_ref"]["digest"]
                == sha256(canonical_json(cfg).encode()).hexdigest()
                and candidate["source_files"][f"pallas_kernels/kernels/{kernel}.py"]
                == b["source_ref"]["digest"]
                and store.get(b["parent_id"]).candidate_id == b["candidate_id"],
                "Foreign call binding",
            )
            fixture = json.loads(read(prefix + "fixture_identity.json"))
            check(
                fixture["sha256"] == workload.spec["fixture_sha256"] == rr["fixture_sha256"], "Mixed fixtures"
            )
            flags = read(prefix + "compiler_environment.json")
            # Only dump destinations can differ across calls. Preserve flags, versions and device identity.
            normalized = re.sub(rb'(--xla_(?:mosaic_|jf_)?dump_to=)[^" ]+', rb"\1<path>", flags)
            current = sha256(normalized).hexdigest()
            if flag_digest is None:
                flag_digest = current
            check(flag_digest == current, "Mixed compiler settings")
            raw_refs = []
            for w in rr["profile"]["windows"]:
                ref = w["raw_xplane"]
                name = ref["path"]
                check(
                    name.startswith(prefix + "profile/")
                    and name not in raw_paths
                    and files[name] == {"size_bytes": ref["size_bytes"], "sha256": ref["sha256"]},
                    "Foreign XPlane",
                )
                read(name)
                raw_refs.append(ref["sha256"])
                raw_paths.add(name)
            before = read(prefix + "public_before_opt.hlo")
            optimized = read(prefix + "public_optimized.hlo")
            hlo = parse_hlo(optimized.decode(), rr["graph"]["optimized"]["body_sha256"])
            calls.append(
                {
                    "run": rid,
                    "source": b["source_ref"]["digest"],
                    "candidate": r["original_id"],
                    "config": cfg,
                    "baseline": r["baseline"],
                    "us": r["ms"] * 1000,
                    "hlo": hlo,
                    "xplane": raw_refs,
                    "before_sha256": sha256(before).hexdigest(),
                    "optimized_sha256": sha256(optimized).hexdigest(),
                    "compiler_flags_sha256": sha256(flags).hexdigest(),
                    "evaluation_id": r["evaluation_id"],
                    "cache_width": fixture["inputs"]["items"][2]["shape"][-1]
                    if kernel == "mla_decode"
                    else None,
                }
            )
        check(len(calls) == len(selected) == len(rows), "Incomplete audit coverage")
        result = compare(calls)
        parent = selected[result["parent_run"]]
        prefix = "runs/" + result["parent_run"] + "/"
        artifacts = [
            store.artifacts.put(read(prefix + name))
            for name in ("public_optimized.hlo", "public_before_opt.hlo", "compiler_environment.json")
        ]
    result.update(
        calls=calls,
        context_id=ctx.id,
        workload_id=workload_id,
        job_id=report["job_id"],
        environment=ctx.environment,
        flags_digest=flag_digest,
        report_sha256=report_ref.digest,
        audit_sha256=report["audit_sha256"],
        level="scheduled_public_hlo",
        llo_analyzed=False,
    )
    from .tpu_llo import compiler_signals
    compiler_signals(store,rows,result)
    if int(spec['round_id'].split('-')[-1]) >= 6:
        check(result['llo_analyzed'], 'Current compiler evidence required')
    return parent, result, artifacts
