from __future__ import annotations
import hashlib
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
ROOT = Path("/mnt/d/rsi-kernel-agent")
CAND = ROOT / ".artifacts/rsi-loop/20261221-v2/S1/implementation/sources/mla-decode-tree-v3"
FIX = Path("/home/fengluo/.cache/rsi-campaign-20261214/round-10/source/payload/fixtures/mla_decode")
RUNNER_PATH = Path("/home/fengluo/.cache/rsi-campaign-20261214/round-10/source/payload/tpu_round_runner.py")
OUT = ROOT / ".artifacts/rsi-loop/20261221-v2/S1/implementation/mla-decode-v3-preflight-full"
OUT.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("tpu_round_runner_v3_full", RUNNER_PATH)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
fixture = json.loads((FIX / "fixture.json").read_text())
config = json.loads(json.dumps(fixture["candidate"]["config"]))
config["tiling"]["block_size"] = 4096
config["name"] = "mla_decode_tree_v3"
candidate = {"kernel": "mla_decode", "config": config, "expected_jax": "0.8.1", "source_root": str(CAND)}

jax, kernel, identities = runner.runtime(candidate, cpu=True)
inputs = runner.load_tree(fixture["inputs"], FIX)
reference = runner.load_tree(fixture["reference"], FIX)
ref_spec = importlib.util.spec_from_file_location("mla_decode_reference_v3_full", CAND / "jax_ops/mla_decode.py")
ref_module = importlib.util.module_from_spec(ref_spec)
ref_spec.loader.exec_module(ref_module)

def fresh(values):
    return jax.block_until_ready(jax.tree.map(lambda x: jax.device_put(np.array(x, copy=True)), values))

def owner(values, updated):
    _, new, cache, lengths = map(np.asarray, values)
    expected = cache.copy()
    for b, length in enumerate(lengths):
        expected[b, int(length) - 1, :new.shape[1]] = new[b]
    np.testing.assert_array_equal(expected.view(np.uint16), np.asarray(updated).view(np.uint16))

def reference_for(values):
    q, new, cache, lengths = values
    outputs = []
    cache_array = np.asarray(cache)
    new_array = np.asarray(new)
    for b, length in enumerate(np.asarray(lengths)):
        one_cache = np.array(cache_array[b:b+1], copy=True)
        one_cache[0, int(length) - 1, :new_array.shape[1]] = new_array[b]
        outputs.append(ref_module.mla_decode_reference(
            ref_module._pad_last_dim(q[b:b+1], one_cache.shape[-1]), one_cache, 512, seq_len=int(length),
            sm_scale=config["params"]["sm_scale"], soft_cap=None))
    return jax.block_until_ready(jax.numpy.concatenate(outputs, axis=0))

try:
    actual = jax.block_until_ready(kernel(*fresh(inputs), interpret_mode=True))
    owner(inputs, actual[1])
    full = runner.compare_outputs(actual, reference, {(1,)})

    boundary_rows = []
    for length in (1, 2, 127, 128, 4095, 4096, 4097, 16384):
        values = (inputs[0], inputs[1], inputs[2], np.full((len(inputs[3]),), length, np.int32))
        got = jax.block_until_ready(kernel(*fresh(values), interpret_mode=True))
        owner(values, got[1])
        expected = reference_for(values)
        compare = runner.compare_outputs(got[0], expected, set())
        boundary_rows.append({
            "length": length,
            "passed": compare["passed"],
            "failed_elements": sum(leaf.get("failed_elements", 0) for leaf in compare["leaves"]),
            "max_abs_error": max((leaf.get("max_abs_error", 0.0) for leaf in compare["leaves"]), default=0.0),
        })

    def public_call(*args):
        return kernel(*args, interpret_mode=False)

    fn = jax.jit(public_call, donate_argnums=(2,))
    lowered = fn.trace(*fresh(inputs)).lower(lowering_platforms=("tpu",))
    opts = runner._hlo_module_api().HloPrintOptions()
    opts.print_backend_config = True
    hlo = lowered.compiler_ir("hlo").as_hlo_module().to_string(opts)
    (OUT / "public.hlo").write_text(hlo)
    hlo_report = runner.public_hlo_report(hlo, "mla_decode")
    strict = runner.validate_public_decode_hlo(hlo)
    stable_module = lowered.compiler_ir("stablehlo")
    stable = str(stable_module)
    (OUT / "public.stablehlo").write_text(stable)
    result = {
        "status": "passed",
        "candidate": "mla-decode-tree-v3",
        "identities": identities,
        "input_contract": {
            "shape": config["shape"],
            "dtype": config["dtype"],
            "tolerance": config["tolerance"],
            "tiling": config["tiling"],
            "semantic_params": config["params"],
        },
        "full": full,
        "boundary": boundary_rows,
        "hlo": hlo_report,
        "strict_hlo": strict,
        "hlo_sha256": hashlib.sha256(hlo.encode()).hexdigest(),
        "stablehlo_sha256": hashlib.sha256(stable.encode()).hexdigest(),
        "stablehlo_bytes": len(stable),
    }
    (OUT / "report.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
except Exception as exc:
    failure = {"status": "failed", "candidate": "mla-decode-tree-v3", "error_type": type(exc).__name__, "error": str(exc)}
    (OUT / "report.json").write_text(json.dumps(failure, indent=2, sort_keys=True) + "\n")
    traceback.print_exc()
    print(json.dumps(failure, sort_keys=True))
    sys.exit(1)

