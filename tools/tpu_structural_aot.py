"""Compile already reviewed structural StableHLOs locally for a one-chip v6e target.

Run under the campaign host Python. Set RSI_AOT_PYTHON to a Python with the
locked JAX, jaxlib and libtpu. No TPU login, code execution from ZIP or device run.
"""

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path

from tpu_method1 import read, require, sha, write

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / ".artifacts/tpu-campaign-20261214/round-10"
OUT = D / "aot-lloscope"
TOPOLOGY = "v6e:1x1"
TARGET = 'custom_call_target="tpu_custom_call"'


def worker(source, dest):
    # This child only parses the already lowered module and asks PJRT to compile it.
    import importlib.metadata as md

    import jax
    import numpy as np
    from jax._src import compiler
    from jax._src.interpreters import mlir
    from jax.experimental import topologies
    from jaxlib import _jax
    from jaxlib.mlir import ir

    versions = {k: md.version(k) for k in ("jax", "jaxlib", "libtpu")}
    require(
        versions == {"jax": "0.8.1", "jaxlib": "0.8.1", "libtpu": "0.0.30"},
        "Compiler drift",
    )
    (device,) = topologies.get_topology_desc(
        TOPOLOGY, platform="tpu", chips_per_host_bounds=(1, 1, 1)
    ).devices
    require(
        jax.default_backend() == "cpu"
        and isinstance(device.client, _jax.CompileOnlyPyClient),
        "A compile-only target is required",
    )
    data = source.read_bytes()
    with mlir.make_ir_context():
        mod = ir.Module.parse(data.decode())
        require(mod.operation.verify(), "Invalid StableHLO")
        opts = compiler.get_compile_options(
            1,
            1,
            device_assignment=np.array([[device]], dtype=object),
            backend=device.client,
        )
        executable = compiler.backend_compile(
            device.client, mod, _jax.DeviceList((device,)), opts
        )
        (module,) = executable.hlo_modules()
        (dest / "after.hlo").write_text(module.to_string())
    write(
        dest / "compiler.json",
        {
            "versions": versions,
            "client": type(device.client).__name__,
            "topology": TOPOLOGY,
            "backend": jax.default_backend(),
            "stablehlo_sha256": sha256(data).hexdigest(),
        },
    )


def calls(text):
    for line in text.splitlines():
        if TARGET in line:
            config = json.JSONDecoder().raw_decode(
                line.partition("backend_config=")[2]
            )[0]
            body = base64.b64decode(config["custom_call_config"]["body"], validate=True)
            yield sha256(body).hexdigest(), line, config


def link_units(folder, candidate, layout):
    """Join by stable Mosaic bytecode across public HLO, optimized HLO and schedule."""
    from rsi_kernel_agent.workflow.tpu_llo import PASSES, UNITS

    expected = UNITS[candidate["kernel"]]
    before = D / "preflight" / candidate["id"] / "public.hlo"
    original = list(calls(before.read_text()))
    require(
        [(e["index"], e["body_sha256"], e["hlo_sha256"], e["verified"]) for e in layout]
        == [(i, b, sha(before), True) for i, (b, _, _) in enumerate(original)],
        "Unbound lowering",
    )
    roles = {
        b: re.search(r'op_name="[^"]*?([a-z_]+)/pallas_call"', line)[1]
        for b, line, _ in original
    }
    require(
        len(original) == len(roles) == len(expected)
        and set(roles.values()) == expected,
        "Bad units",
    )
    optimized = list(calls((folder / "after.hlo").read_text()))
    require(
        len(optimized) == len(roles) and {b for b, _, _ in optimized} == roles.keys(),
        "Mosaic body changed or removed during compilation",
    )
    groups = {}
    for body, line, config in optimized:
        name = re.search(r"%([\w.-]+) = ", line)[1]
        files = {}
        ids = set()
        for path in folder.glob(f"*-{name}-*.txt"):
            match = re.fullmatch(
                r"(\d+)-" + re.escape(name) + r"-\d+-(.+)\.txt", path.name
            )
            require(
                match and match[2] in PASSES and match[2] not in files,
                "Unexpected or duplicate pass",
            )
            ids.add(match[1])
            files[match[2]] = path
        require(
            files.keys() == PASSES and len(ids) == 1, "Incomplete or mixed pass group"
        )
        schedule = list(calls(files["schedule-analysis_final_bundles"].read_text()))
        require(
            len(schedule) == 1
            and schedule[0][0] == body
            and f"%{name} = " in schedule[0][1],
            "Schedule points to another computation",
        )
        vmem_values = [
            int(v["size"])
            for v in config.get("used_scoped_memory_configs", [])
            if int(v["memory_space"]) == 1
        ]
        vmem = vmem_values[0] if len(vmem_values) == 1 else None
        require(name not in groups, "Duplicate compiled unit")
        groups[name] = {
            "role": roles[body],
            "body_sha256": body,
            "scoped_vmem_bytes": vmem,
            "passes": {p.name: sha(p) for p in files.values()},
        }
    return groups


def check_inputs():
    from tpu_method1 import check_round, validate

    state = D / "state"
    plan = read(state / "plan.json")
    seal = read(state / "seal.json")
    pre = read(D / "history/memory-preflight-receipt.json")
    require(
        sha(D / "plan.json")
        == sha(state / "plan.json")
        == seal["plan_sha256"]
        == pre["plan_sha256"]
        and sha(state / (plan["name"] + ".zip")) == seal["sha256"]
        and pre["verified_restoration"],
        "Unverified plan or preflight",
    )
    src = Path.home() / ".cache/rsi-campaign-20261214" / D.name / "source"
    validate(plan, src)
    require(
        all(check_round(plan, src, D / "preflight").values())
        and plan["round_id"] == D.name
        and sha(D / "round.json") == plan["files"]["payload/round.json"],
        "Wrong CPU or plan identity",
    )
    candidates = read(D / "round.json")["candidates"]
    require(
        [c["id"] for c in candidates] == plan["checks"] and len(candidates) == 18,
        "Missing candidates",
    )
    return candidates


def compile_all():
    from lloscope.ingest.capture import dump_environment

    py = os.environ["RSI_AOT_PYTHON"]
    layout = read(D / "layout/main.json")
    candidates = check_inputs()
    for c in candidates:
        cid = c["id"]
        source = D / "preflight" / cid / "public.stablehlo"
        out = OUT / cid
        entries = [e for e in layout if e["id"] == cid]
        if (out / "compile.json").is_file():
            receipt = read(out / "compile.json")
            require(
                receipt["candidate"] == cid
                and receipt["compiler"]["stablehlo_sha256"] == sha(source)
                and receipt["optimized_sha256"] == sha(out / "after.hlo")
                and receipt["units"] == link_units(out, c, entries),
                "Changed prior compilation",
            )
            continue
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            with dump_environment(
                scratch, TOPOLOGY, "cpu-aot", capture_xla=False
            ) as env:
                env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
                subprocess.run(
                    [
                        py,
                        "-B",
                        str(Path(__file__).resolve()),
                        "--worker",
                        str(source),
                        tmp,
                    ],
                    env=env,
                    check=True,
                    timeout=300,
                )
            units = link_units(scratch, c, entries)
            compiler = read(scratch / "compiler.json")
            require(compiler["stablehlo_sha256"] == sha(source), "Changed StableHLO")
            out.mkdir(parents=True, exist_ok=True)
            for group in units.values():
                for name in group["passes"]:
                    shutil.copyfile(scratch / name, out / name)
            shutil.copyfile(scratch / "after.hlo", out / "after.hlo")
            write(
                out / "compile.json",
                {
                    "candidate": cid,
                    "compiler": compiler,
                    "units": units,
                    "optimized_sha256": sha(out / "after.hlo"),
                },
            )
            print(
                "AOT",
                cid,
                {g["role"]: g["scoped_vmem_bytes"] for g in units.values()},
                flush=True,
            )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1:] == ["compile"]:
        sys.path.insert(0, str(ROOT / "src"))
        compile_all()
    else:
        raise SystemExit("Usage: tpu_structural_aot.py compile")
