"""Reproduce the submitted rewrites and shadow math from local inputs without a TPU client."""

import inspect
import json
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from tpu_structural_templates import rewrite
from tpu_structural_verify import ROOT, C, digest, load, verify_preflight

sys.path.insert(0, str(ROOT / "src"))
from rsi_kernel_agent.profiler import attention_cpu


def check_kernel(z, directory, kernel, info, candidates):
    study = C / info["study_file"]
    assert digest(study) == info["study_hash"]
    parent = load(study)
    assert parent["selected"] == info["selection"] and parent["cpu"]["status"] == "passed"
    arm = next(c for c in parent["decision"]["calls"] if c["run"] == parent["decision"]["parent_run"])
    assert arm["source"] == info["source_refs"]["A"]
    ref = candidates[info["rows"][0]["id"]]
    path = f"pallas_kernels/kernels/{kernel}.py"
    source = z.read("payload/" + ref["source_root"] + "/" + path)
    assert sha256(source).hexdigest() == arm["source"]
    op = info["selection"].removeprefix("rewrite-")
    assert op.split("-") == parent["cpu"]["ops"]
    hashes = {}
    for row, letter in zip(info["rows"], "ABCBA", strict=True):
        spec = candidates[row["id"]]
        assert row["arm"] == letter and spec["config"] == ref["config"] == arm["config"]
        expected = source if letter == "A" else rewrite(kernel, op, letter, source.decode()).encode()
        assert expected == z.read("payload/" + spec["source_root"] + "/" + path)
        hashes[letter] = sha256(expected).hexdigest()
        assert hashes[letter] == info["source_refs"][letter] == row["source_sha256"]
        assert spec["source_files"] == {**ref["source_files"], path: hashes[letter]}
    assert len(set(hashes.values())) == 3
    cpu = attention_cpu.check_frozen(directory / kernel, arm, parent["cpu"]["ops"])
    assert cpu["status"] == "passed" and cpu["failed_elements"] == 0
    assert all(
        cpu[k] == parent["cpu"][k]
        for k in ("fixture_sha256", "elements", "output_shape", "tolerance", "cache")
    )
    return {"rewrite": op, "reproduced_sources": hashes, "shadow_math": cpu}


def replay(number):
    if not __debug__ or number not in (6, 7, 8, 9, 10):
        raise ValueError("Use a structural round with checks enabled")
    d = C / f"round-{number:02}"
    state = d / "state"
    receipt = load(state / "submission.json")
    fixtures = load(d / "fixture-hashes.json")
    assert fixtures == load(C / "round-05/fixture-hashes.json") and len(fixtures) == 29
    verify_preflight(d, receipt, fixtures)
    archive = state / (load(state / "plan.json")["name"] + ".zip")
    groups = {}
    with ZipFile(archive) as z, tempfile.TemporaryDirectory() as tmp:
        assert len(z.namelist()) == len(set(z.namelist()))
        assert z.read("payload/round.json") == (d / "round.json").read_bytes()
        assert z.read("payload/payload-manifest.json") == (d / "payload-manifest.json").read_bytes()
        candidates = {c["id"]: c for c in load(d / "round.json")["candidates"]}
        directory = Path(tmp)
        for name, expected in fixtures.items():
            path = directory / name
            assert path.resolve().is_relative_to(directory.resolve())
            path.parent.mkdir(exist_ok=True, parents=True)
            with z.open("payload/fixtures/" + name) as reader, path.open("xb") as out:
                while chunk := reader.read(1024**2):
                    out.write(chunk)
            assert digest(path) == expected
        for kernel, info in load(d / "controller-variants.json").items():
            groups[kernel] = check_kernel(z, directory, kernel, info, candidates)
            print(
                number,
                kernel,
                info["selection"],
                groups[kernel]["shadow_math"]["elements"],
                "elements verified",
                flush=True,
            )
    assert set(groups) == {"gqa_fwd", "mla_decode", "mla_fwd"}
    result = {
        "round": number,
        "job": receipt["job_id"],
        "zip_sha256": receipt["zip_sha256"],
        "fixtures": len(fixtures),
        "shadow_math_sha256": sha256(inspect.getsource(attention_cpu).encode()).hexdigest(),
        "groups": groups,
    }
    (d / "host-replay.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        replay(int(arg))
