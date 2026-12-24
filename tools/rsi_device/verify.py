"""Recompute one sealed paired screen. No promotion or shared memory writes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median, quantiles
import sys
import zipfile


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def verify_windows(plan, rows):
    require(len(rows) == len(plan) and len({w["id"] for w in rows}) == len(plan), "window inventory")
    for window, row in zip(plan, rows):
        require(all(row.get(k) == v for k, v in window.items()), "window binding")
        samples = row.get("samples_ps", [])
        require(len(samples) == window["events"] == 20 and all(type(t) is int and t > 0 for t in samples),
                "invalid device samples")


def compare_windows(rows, control, trial, rule):
    require(len({(r["layout"],r["scope"]) for r in rows}) == 1, "mixed block")
    data = {(r["arm"], r["direction"]): r["samples_ps"] for r in rows}
    require(len(data) == len(rows), "duplicate window")
    fwd, rev = "forward", "reverse"
    def pair(arm):
        return [median(data[arm, d]) for d in (fwd, rev)]
    p, x = pair(control), pair(trial)
    drift = abs(p[1]-p[0]) / p[0]
    gains = [(before-after)/before for before, after in zip(p, x)]
    stable = drift <= rule["max_drift"]
    ratio = median(data[trial, fwd] + data[trial, rev]) / median(data[control, fwd] + data[control, rev])
    return dict(control=control, trial=trial, drift=drift, stable=stable, gain_by_sweep=gains,
                passed=stable and min(gains) > rule["min_gain_exclusive"], pooled_gain=1-ratio)


def summarize(samples):
    return dict(n=len(samples), mean_ps=mean(samples), p50_ps=median(samples),
                p90_ps=quantiles(samples,n=10,method="inclusive")[8], min_ps=min(samples), max_ps=max(samples))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def audit(root):
    import numpy as np
    import ml_dtypes
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import tpu_method1 as m
    state, payload = root/"state", root/"source/payload"
    job, receipt, pub, plan = [m.read(state/name) for name in ("job-status.json", "submission.json",
                                                                   "publication_manifest.json", "plan.json")]
    m.require_success(job, pub)
    require(__debug__ and job["id"] == receipt["job_id"] and job["name"] == receipt["job_name"] and
            receipt["plan_sha256"] == m.sha(state/"plan.json") and pub["round_id"] == plan["round_id"] and
            pub["input_zip_sha256"] == receipt["zip_sha256"] == m.read(state/"seal.json")["sha256"] and
            pub["payload_manifest_sha256"] == plan["files"]["payload/payload-manifest.json"], "unbound job")
    m.validate(plan, root/"source")
    m.check_round(plan, root/"source", root/"preflight")
    descriptor = m.read(payload/"round.json")
    loop = descriptor["manifest"]
    # Load the reviewed local parsers only, never Python files from the results ZIP.
    sys.path.insert(0, str(payload/"src"))
    from batch_trace import parse_group
    from timing import parse
    archive = state/"audit.zip"
    require(m.sha(archive) == pub["audit_bundle"]["sha256"], "changed audit bundle")
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        require(z.testzip() is None and len(names) == len(z.namelist()), "invalid archive")
        raw = z.read("download-manifest.json")
        require(digest(raw) == pub["download_manifest_sha256"], "changed inventory")
        files = json.loads(raw)
        def read(name):
            blob = z.read(name)
            require(files[name] == dict(size_bytes=len(blob),sha256=digest(blob)), "digest mismatch: " + name)
            return blob
        status = json.loads(read("round_status.json"))
        require(status["status"] == "completed" and not status["failed_windows"] and
                status["completed_windows"] == plan["execution_sequence"] == status["execution_sequence"] and
                status["input_sha256"] == receipt["zip_sha256"], "incomplete run")
        def report(base, arm, family):
            r = json.loads(read(base+"report.json"))
            require(r["arm"] == arm and r["status"] == "passed" and r["backend"] == "tpu" and
                    r["numerics"]["passed"] and r["measure_sha256"] == m.sha(payload/"measure.py") and
                    r["round_sha256"] == plan["round_descriptor_sha256"], "run binding")
            fixture = payload/"fixture.json" if family == "flex" else payload/"fixtures/mla_decode/fixture.json"
            require(m.sha(fixture) == r["fixture_sha256"], "wrong fixture")
            for name, key in (("public.hlo","hlo_sha256"),("stable.hlo","stable_sha256"),("optimized.hlo","executable")):
                require(digest(read(base+name)) == r[key], "program artifact mismatch")
            return r
        front = "runs/flex/"
        flex = json.loads(read(front+"flex.json"))
        verify_windows([w for w in loop["windows"] if w["family"]=="flex_packed"], flex)
        programs, traces, identities, rows = {}, {}, {}, []
        for arm,cfg in descriptor["flex"].items():
            r = report(front+arm+"/", arm, "flex")
            require(r["config"]==cfg and r["custom_calls"]==1 and r["scope"]=="main_kernel" and
                    r["layouts_checked"]==loop["selected_layouts"] and r["scoped_vmem_limit_kib"]==98304,
                    "wrong Flex configuration")
            programs[arm] = r
        group_len = 20 * len(programs)
        for i,row in enumerate(flex):
            arm, key = row["arm"], row["layout"]
            r = programs[arm]
            sample = r["layout_results"][key]
            require(sample["numerics"] == row["numerics"] and sample["numerics"]["passed"] and
                    sample["numerics"]["bad"] == 0 and sample["numerics"]["n"] == 100663296 and
                    sample["reference_sha256"]==row["reference_sha256"], "Flex correctness")
            name = row["path"]
            require(name == key+"-"+row["direction"]+".xplane.pb", "trace identity")
            if name not in traces:
                blob = read(front+name)
                traces[name] = digest(blob), parse_group(blob, r["device_id"], group_len)
            sha, events = traces[name]
            first = (i % len(programs))*20
            actual = events[first:first+20]
            require(row["first_step"]==first and sha==row["trace_sha256"] and row["device_events"]==actual and
                    row["samples_ps"]==[e["main_ps"] for e in actual], "trace sample mismatch")
            pid, = {e["pid"] for e in actual}
            require(identities.setdefault(arm,pid)==pid, "Flex program changed")
            rows.append(dict(row, executable=r["executable"], program_id=pid))
        fixtures = payload/"fixtures/mla_decode"
        refs = m.read(fixtures/"fixture.json")["reference"]["items"]
        tensor_names = {files[k]["sha256"]: k for k in names if k.endswith(".bin")}
        for w in loop["windows"]:
            if w["family"]!="mla_decode":
                continue
            arm, direction = w["arm"],w["direction"]
            base = f"runs/mla_decode/{arm}/{direction}/"
            r = report(base, arm, "decode")
            require(r["direction"] == direction and r["scope"] == "public_call" and r["cache_bit_exact"] and
                    r["graph"]["expanded_mosaic_custom_calls"] == r["custom_calls"] == 2 and
                    r["config_sha256"] == digest(json.dumps(descriptor["decode"][arm],sort_keys=True).encode()), "Decode binding")
            blob = read(base+"decode.xplane.pb")
            timing = parse(blob,r["device_id"])
            require(timing == r["window"] and timing["qualified"], "Decode timing")
            for index, ref in enumerate(refs):
                target = files[base+f"actual_{index}.bin"]
                require(target["size_bytes"] == ref["size_bytes"] and m.sha(fixtures/ref["file"])==ref["sha256"], "wrong output")
                if index == 1:
                    require(target["sha256"] == ref["sha256"], "wrong cache bytes")
                elif target["sha256"] != ref["sha256"]:
                    output = np.frombuffer(read(tensor_names[target["sha256"]]),dtype=ml_dtypes.bfloat16).astype(float)
                    reference = np.fromfile(fixtures/ref["file"],dtype=ml_dtypes.bfloat16).astype(float)
                    require(np.isfinite(output).all() and np.allclose(output,reference,rtol=.01,atol=.01), "Decode output")
            rows.append(dict(w, samples_ps=timing["samples_ps"], executable=r["executable"], trace_sha256=digest(blob)))
        verify_windows(loop["windows"],rows)
    comparisons = {}
    for layout in [*loop["selected_layouts"], "decode"]:
        block = [r for r in rows if r["layout"] == layout]
        control = "MLA-P" if layout=="decode" else "P"
        comparisons[layout] = {a:compare_windows(block, control, a, loop["screen"])
                               for a in sorted({w["arm"] for w in block}-{control})}
    return dict(job=job["id"], decision="retain", confirmation=False, scope="screen_only", comparisons=comparisons,
                n_windows=len(rows), device_samples=sum(len(r["samples_ps"]) for r in rows),
                flex_output_check="device_report", decode_output_check="host_rechecked",
                windows=[dict(id=r["id"], scope=r["scope"], executable=r["executable"], trace_sha256=r["trace_sha256"],
                              stats=summarize(r["samples_ps"])) for r in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = audit(args.root)
    (args.root/"verified-screen.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print({k:v for k,v in result.items() if k not in ("windows", "comparisons")})
