"""Materialize an isolated, reviewed successor to a measured Method1 round."""

import sys
from pathlib import Path
from zipfile import ZipFile

from tpu_campaign_history import KERNELS, C, ExperimentStore, W, check, read, write
from tpu_campaign_insights import file_hash
from tpu_structural_templates import rewrite
from tpu_structural_verify import verify_web_selection, verify_research

from rsi_kernel_agent.workflow.controller import Controller

REASONS = {
    **{(k, 'fold'): ('Preserve the parent tiling and ' + invariant + '. B appends 128 identical ones to V inside PV, '
                    'accumulating the BF16-rounded denominator and numerator together. C sums the same '
                    'rounded weights separately in FP32. Compare aligned dot work, reduction and latency.')
       for k, invariant in [('gqa_fwd', 'resident causal grouping'), ('mla_decode', 'full cache alias and four updates of the softmax state'),
                            ('mla_fwd', 'guarded A09 triangular 256-column projections')]},
    ('gqa_fwd', 'base2-peel'): 'Only peel the last 128-query panel at 896, keeping the other seven intact. B rescales the score differences, C scales before the maximum. Check the extra merge against the 1211 regression.',
    ('mla_decode', 'base2-normalize'): 'Preserve one cache append, alias and full-width reciprocal. B rescales differences, C rescales before the online maximum. Check the prepare and attention calls separately.',
    ('mla_fwd', 'normalize-panel'): 'Keep 256-column clipped A09 panels and the frozen shift. B scales before transpose, C after. Check whether duplicated reductions dominate the saved masked work.',
    (
        "gqa_fwd",
        "normalize",
    ): "On single-stage contiguous queries B normalizes weights before the BF16 PV contraction. C divides the output by the denominator. Compare reduced-precision errors and listing size.",
    (
        "mla_decode",
        "normalize",
    ): "Apply one reciprocal per head after the final cache block. B scales all 512 features together, C uses two 256-wide stripes. The zero-length guard is retained.",
    (
        "mla_fwd",
        "normalize",
    ): "Use one reciprocal per column and apply it before or after transposing the result. Preserve A09 shift and all lse outputs.",
    (
        "gqa_fwd",
        "base2",
    ): "Use native exp2. B scales the shifted scores, C scales before finding the maximum. Preserve original LSE units when requested.",
    (
        "mla_decode",
        "base2",
    ): "Use native exp2 for weights and online merge. B rescales differences, C rescales logits before the running maximum. Preserve all cache bytes.",
    (
        "mla_fwd",
        "panel",
    ): "Fuse mask, A09 exponential, reduction and PV into clipped column panels. B keeps 256 columns, C uses 128. Requires the checked A09 guard.",
    (
        "gqa_fwd",
        "peel",
    ): "Split at aligned causal boundaries, preserve masked 128-wide suffix. B peels all panels, C only panels ending after 512. No ragged FLOP savings assumed.",
    (
        "mla_decode",
        "stripe",
    ): "QK splits at 256 or 512 and PV at 256. Reread updated VMEM after one append. Preserve a full cache and alias. No reduction in allocation assumed.",
    (
        "mla_fwd",
        "rope",
    ): "Use separate PE and content contractions with 64 PE padding. B preserves 256 panel, C tests 512. Verify entry copies in scheduled HLO.",
}


def stage(n):
    check(n in [6, 7, 8, 9, 10] and __debug__, "Unexpected round")
    d = C / f"round-{n:02}"
    prev = C / f"round-{n - 1:02}"
    check(not (d / "plan.json").exists() and not (d / "state").exists(), "Already sealed")
    job = read(prev / "state/submission.json")["job_id"]
    check(read(prev / "job-status.json")["status"] == "SUCCEEDED", "Parent failed")
    res = C / 'round-09-dry-run/research' if n == 9 else C / f"research/{job}"
    if n == 10:
        res = C / 'web-research' / str(job)
    res = res / read(res / "latest.json")["version"]
    summary = read(res / "summary.json")
    check(
        summary["verified_restoration"]
        and file_hash(res / "research-store.zip") == summary["sealed_sha256"],
        "Store changed",
    )
    if n >= 9:
        check(job == {9: 1231, 10: 1303}[n] and summary['memory_sha256'] == file_hash(prev / f'history/memory-{job}.zip'),
              'Incorrect parent snapshot')
        for kernel in KERNELS:
            report = read(res / kernel / 'research.json')
            verify_web_selection(report, fold=n == 10)
            check(verify_research(report) == 'full_shape_passed', 'Missing full-shape review')
    root = W / d.name / "memory"
    if not root.exists():
        with ZipFile(res / "research-store.zip") as z:
            check(all((root / p).resolve().is_relative_to(root) for p in z.namelist()), "Unsafe entry")
            z.extractall(root)
        (root / "provenance").write_text(summary["sealed_sha256"])
    check((root / "provenance").read_text() == summary["sealed_sha256"], "Different research basis")
    store = ExperimentStore(root / "store.sqlite3", root / "artifacts")
    memory = read(prev / f"history/memory-{n - 1}.json")["rows"]
    old = read(prev / "round.json")
    proof = {}
    for k in KERNELS:
        p = res / k / "research.json"
        check(file_hash(p) == summary["kernels"][k]["sha256"], "Research changed")
        report = read(p)
        decision = report["decision"]
        check(
            str(job) == str(decision["job_id"]) and (n == 6 or decision["llo_analyzed"]),
            "Evidence is stale",
        )
        parent = next(
            r for r in memory if str(r["job"]) == str(job) and r["original_run"] == decision["parent_run"]
        )
        src = next(c for c in old["candidates"] if c["id"] == parent["original_id"])
        code = (
            W / prev.name / "source/payload" / src["source_root"] / f"pallas_kernels/kernels/{k}.py"
        ).read_bytes()
        op = report["selected"].removeprefix("rewrite-")
        sources = {"A": code, **{a: rewrite(k, op, a, code.decode()).encode() for a in "BC"}}
        ctl = Controller(store, "tpu-" + k, None)
        item = ctl.prepare_structural_batch(report, parent, n, sources, REASONS[k, op])
        proof[k] = dict(
            id=item.id, **item.details, study_file=str(p.relative_to(C)), study_hash=file_hash(p)
        )
        for a in "BC":
            q = d / "overlays" / a / f"{k}.py"
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_bytes(sources[a])
        print("Controller", k, op, item.id, flush=True)
    write(d / "controller-variants.json", proof)
    generate(d, prev, job, n)


def generate(d, prev, job, n):
    template = C / "round-05"

    def adapt(name):
        text = (template / name).read_text().replace("round-05", d.name).replace("round-04", prev.name)
        return (
            text.replace("1215-r05", f"1216-r{n:02}")
            .replace("round 05", f"round {n:02}")
            .replace("1169", str(job))
        )

    for name in ["flow.py", "watch.py", "transfer_check.py", "layout.py", "queue_check.py"]:
        (d / name).write_text(adapt(name))
    s = adapt("build.py")
    s = (
        s[: s.index("PARENT_SHA=")]
        + f"""PARENT_SHA={file_hash(prev / "payload-manifest.json")!r}
FIXED={file_hash(prev / "round.json")!r}
PROOF={file_hash(d / "controller-variants.json")!r}
"""
        + Path(__file__).with_name("tpu_structural_design.py.in").read_text()
        + "\n"
        + s[s.index("def build():") :]
    )
    i = s.index("    for folder in")
    j = s.index("    os.chdir(B)")
    s = (
        s[:i]
        + """    materialize(old)
"""
        + s[j:]
    )
    s = s.replace(
        "        assert not src", """        if src:c.update(source_root=src,source_files=hashes(B/src))"""
    )
    (d / "build.py").write_text(s)


def verify_script(n):
    d = C / f"round-{n:02}"
    old = C / "round-05"
    receipt = read(d / "state/submission.json")
    job = receipt["job_id"]
    name = read(d / "plan.json")["name"]
    prev = read(d / "plan.json")["parent_job_id"]
    text = (old / "verify.py").read_text()
    for suffix in [
        "state/plan.json",
        "payload-manifest.json",
        "round.json",
        "state/NAME.zip",
        "state/NAME-delta.zip",
        "state/NAME.yaml",
    ]:
        x = file_hash(old / suffix.replace("NAME", "rsi-four-1215-r05-yaml"))
        check(text.count(x) == 1, "Template changed")
        text = text.replace(x, file_hash(d / suffix.replace("NAME", name)))
    text = (
        text.replace("==1194", f"=={job}")
        .replace("==1169", f"=={prev}")
        .replace("round-05", d.name)
        .replace("fifth-round", d.name)
    )
    template = read(old / "state/submission.json")
    check(template["job_id"] == 1194 and text.count(template["job_name"]) == 1, "Template changed")
    text = text.replace(template["job_name"], receipt["job_name"]).replace(
        "rsi-four-1215-r05-yaml", name
    )
    path = d / "verify.py"
    if path.exists():
        check(path.read_text() == text, "Receipt changed")
    else:
        path.write_text(text)


if __name__ == "__main__":
    n = int(sys.argv[1])
    if sys.argv[2:] not in ([], ['verify']):
        raise SystemExit('Unexpected mode')
    (verify_script if sys.argv[2:] == ["verify"] else stage)(n)
